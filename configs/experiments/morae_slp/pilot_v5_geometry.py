"""V5 pilot round 2 (PHOENIX dev, research only): geometry of the SO(3) endpoint flow.

Arms (same data, frozen V3 mBART features, Haar source, budget, 128 clips as pilot_v5_repa.py):
  x1          6D endpoint regression, uniform time (= pilot_v5_repa control)
  x1_shift    same, shifted clock kappa(t) = t / (s - (s-1) t)  (t=0 noise; s>1 = more time at high noise)
  tau         tangent target: v = log(q_t^-1 q_1) in the body frame of q_t, x1_hat = q_t exp(v)
  tau_shift   tangent target + shifted clock
The network is always conditioned on kappa (the path time). The replanned sampler advances
q_{k+1} = q_k exp((kappa_{k+1}-kappa_k)/(1-kappa_k) * log(q_k^-1 q1_hat)) for both heads; for the
tangent head log(q_k^-1 q1_hat) = v_hat exactly, which is the marginal RFM field direction.
Saves NFE-5 predictions for matched-speed (shrink-to-mean) comparisons.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from configs.experiments.morae_slp.diagnose_generation import RUNS, choose, group
from configs.experiments.morae_slp.wrist_chart_pilot import (
    EMA_DECAY, EXPRESSION_WEIGHT, batch_pose, batch_text, cache_text, encode_chart, decode_chart,
    feature_parents, from_pose, inverse, make_condition, make_probe_model, product, score_arm, to_pose)
from methods.morae_slp.data import valid_frames
from methods.morae_slp.method import Method
from methods.morae_slp.stages import atomic_save
from methods.morae_slp.training import lr_factor, precision_context
from slp import geometry as geom
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk
from slp.tracking.run import RunContext


def kappa(t, s):
    return t / (s - (s - 1) * t)


def net(model, q, expr, k, valid, cond, device):
    feat = torch.cat((geom.matrix_to_6d(geom.quat_to_matrix(q)).flatten(-2), expr), dim=-1)
    with precision_context(device, "bf16"):
        return model(feat, k, valid, cond).float()


def endpoint(out, q, tangent):
    """Predicted q1 (quaternions) and e1 from either head."""
    if tangent:
        v = out[..., :123].reshape(*out.shape[:2], 41, 3)
        return geom.normalize(product(q, geom.aa_to_quat(v))), out[..., 123:]
    m = geom.rotation_6d_to_matrix(out[..., :246].reshape(*out.shape[:2], 41, 6))
    return geom.normalize(geom.aa_to_quat(geom.matrix_to_aa(m))), out[..., 246:]


def train(text, data, parents, fk, hand_mean, args, tangent, s):
    device = torch.device(fk.device)
    torch.manual_seed(args.seed)
    model = make_probe_model("velocity" if tangent else "endpoint", text[0].shape[-1], device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .99), weight_decay=1e-5, fused=True)
    gen = torch.Generator(device=device).manual_seed(args.seed + 10)
    rng = np.random.default_rng(args.seed + 1)
    batches, log = [], []
    order = np.argsort([len(p) for p in data])
    buckets = np.array_split(order, min(12, len(order)))
    started = time.perf_counter()
    for step in range(args.updates):
        if not batches:
            for b in buckets:
                perm = rng.permutation(b)
                batches.extend(perm[i:i + args.batch] for i in range(0, len(perm), args.batch))
            rng.shuffle(batches)
        idx = batches.pop()
        pose, valid = batch_pose(data, idx, device)
        emb, mask = batch_text(text, idx, device)
        b = len(idx)
        k = kappa(torch.rand(b, device=device, generator=gen), s)
        local0 = geom.uniform_hemisphere((*pose.shape[:2], 41), device, gen)
        q0, q1 = (encode_chart(x, parents, "local") for x in (local0, from_pose(pose, fk, hand_mean)))
        omega = geom.quat_to_aa(product(inverse(q0), q1))
        qt = product(q0, geom.aa_to_quat(k[:, None, None, None] * omega))
        e0 = torch.randn((*pose.shape[:2], 10), device=device, generator=gen)
        et = e0 + k[:, None, None] * (pose[..., 123:] - e0)
        drop = torch.rand(b, device=device, generator=gen) < .10
        cond = make_condition(model, emb, mask, drop, device)
        out = net(model, qt, et, k, valid, cond, device)
        if tangent:
            target = ((1 - k)[:, None, None, None] * omega).flatten(-2)   # = log(q_t^-1 q_1)
            rot_err = (out[..., :123] - target).square().sum(-1) / 41
            expr_err = (out[..., 123:] - pose[..., 123:]).square().mean(-1)
        else:
            target = geom.matrix_to_6d(geom.quat_to_matrix(q1)).flatten(-2)
            rot_err = (out[..., :246] - target).square().mean(-1)
            expr_err = (out[..., 246:] - pose[..., 123:]).square().mean(-1)
        loss = ((rot_err + EXPRESSION_WEIGHT * expr_err) * valid).sum() / valid.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 3e-4 * lr_factor(step, min(120, args.updates // 5), args.updates, .10)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()], 1 - EMA_DECAY)
        if (step + 1) % 1000 == 0 or step + 1 == args.updates:
            row = dict(step=step + 1, loss=float(loss.detach()), seconds=round(time.perf_counter() - started, 1))
            log.append(row)
            print(json.dumps(row), flush=True)
    return ema, log


@torch.no_grad()
def sample(model, text, items, lengths, parents, fk, hand_mean, seed, steps, tangent, s):
    device = torch.device(fk.device)
    rng = torch.Generator(device=device)
    grid = kappa(torch.arange(steps + 1, device=device) / steps, s)
    poses = []
    for off in range(0, len(items), 16):
        ids = list(range(off, min(len(items), off + 16)))
        size = [lengths[i] for i in ids]
        valid = valid_frames(torch.tensor(size, device=device), max(size))
        emb, mask = batch_text(text, ids, device)
        cond = make_condition(model, emb, mask, torch.zeros(len(ids), dtype=torch.bool, device=device), device)
        rots, exprs = [], []
        for i, n in zip(ids, size):
            dig = hashlib.blake2b(f"{seed}/{items[i]['name']}".encode(), digest_size=8).digest()
            rng.manual_seed(int.from_bytes(dig, "little"))
            rots.append(geom.uniform_hemisphere((n, 41), device, rng))
            exprs.append(torch.randn((n, 10), device=device, generator=rng))
        q = encode_chart(nn.utils.rnn.pad_sequence(rots, batch_first=True), parents, "local")
        e = nn.utils.rnn.pad_sequence(exprs, batch_first=True)
        for j in range(steps):
            kj = grid[j].expand(len(ids))
            out = net(model, q, e, kj, valid, cond, device)
            q1, e1 = endpoint(out, q, tangent)
            frac = float((grid[j + 1] - grid[j]) / (1 - grid[j]))
            step = geom.quat_to_aa(product(inverse(q), q1))
            q = geom.normalize(product(q, geom.aa_to_quat(frac * step)))
            e = e + frac * (e1 - e)
        pose = to_pose(decode_chart(q, parents, "local"), e, fk, hand_mean).cpu().numpy()
        poses.extend(p[:n].copy() for p, n in zip(pose, size))
    return poses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=8000)
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shift", type=float, default=2.5)
    p.add_argument("--arms", nargs="+", default=["x1", "x1_shift", "tau", "tau_shift"])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    logging.basicConfig(level=logging.INFO)
    fk = default_fk("cuda")
    if fk.mean is None:
        fk._load_stats()
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    name, seed_dir, _ = RUNS[0]
    run = Path("outputs/runs") / f"morae_v2ctrl_{name}" / "morae_slp" / seed_dir
    cfg = load_yaml(run / "config.yaml")
    cfg["method"]["device"] = "cuda"
    cfg["method"]["export_predictions"] = False
    tr, dev = (load_sign_smplx_split(cfg, sp) for sp in ("train", "val"))
    ids = choose(cfg, dev, args.clips)
    items = [dev.inputs[i] for i in ids]
    refs = [dev.targets[i] for i in ids]
    data = [torch.from_numpy(tr.targets[i]) for i in range(len(tr.inputs))]
    (args.output / "plan.json").write_text(json.dumps({
        "research_only": True, "split": "val", "source": str(run),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dev_ids": [r["name"] for r in items]}, indent=2) + "\n")
    base = Method(cfg, RunContext(run, args.seed, logging.getLogger("frozen")))
    base.load_checkpoint(run / "checkpoints/model.pt")
    text_tr, _ = cache_text(base, tr.inputs)
    text_dev, lengths = cache_text(base, items)
    del base
    torch.cuda.empty_cache()
    labels = [group("phoenix", r["name"]) for r in items]
    ref_kin = soke_kinematics(refs)
    results, by_arm = {}, {}
    for arm in args.arms:
        tangent, s = arm.startswith("tau"), (args.shift if arm.endswith("_shift") else 1.0)
        print("arm", arm, "tangent", tangent, "shift", s, flush=True)
        model, log = train(text_tr, data, parents, fk, hand_mean, args, tangent, s)
        atomic_save(model.state_dict(), args.output / f"{arm}_ema.pt")
        metrics, speed = {}, {}
        for steps in (3, 5, 20):
            outs = sample(model, text_dev, items, lengths, parents, fk, hand_mean, args.seed, steps, tangent, s)
            rows = score_arm(outs, refs, fk, hand_mean, parents)
            metrics[str(steps)] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
            speed[str(steps)] = {k: float(v.mean() / ref_kin[k].mean()) for k, v in soke_kinematics(outs).items()}
            if steps == 5:
                np.savez_compressed(args.output / f"{arm}_pred5.npz", **{r["name"].replace("/", "__"): o for r, o in zip(items, outs)})
        by_arm[arm] = metrics
        results[arm] = {"log": log, "speed": speed,
                        "means": {n: {k: float(v.mean()) for k, v in m.items()} for n, m in metrics.items()}}
        if arm != "x1" and "x1" in by_arm:
            results[arm]["delta_vs_x1"] = {
                n: {k: [float(x) for x in cluster_bootstrap_ci(v - by_arm["x1"][n][k], labels, n_boot=4000)[:3]]
                    for k, v in m.items()} for n, m in metrics.items()}
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(arm, json.dumps(results[arm]["means"]["5"]), json.dumps(speed["5"]), flush=True)


if __name__ == "__main__":
    main()
