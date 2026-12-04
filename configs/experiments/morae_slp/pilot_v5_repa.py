"""V5 pilot (PHOENIX dev, research only): pose-space endpoint flow on SO(3) with and without
representation alignment (REPA) of an intermediate DiT block to frozen Sign-JEPA teacher features.

Arms (same data, text features, noise, schedule and budget; local chart, endpoint objective):
  control      lambda = 0
  repa_jepa    lambda > 0, target = LN(sum of the last 4 blocks) of the trained Sign-JEPA teacher
  repa_random  lambda > 0, same architecture with random weights (alignment-without-knowledge control)

Re-uses the machinery of wrist_chart_pilot.py (frozen V3 mBART features and predicted lengths, Haar
hemisphere source, geodesic interpolation, x1 prediction in 6D, re-planned 5/20-step sampler).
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
from torch.nn import functional as F

from configs.experiments.morae_slp.diagnose_generation import RUNS, choose, group
from configs.experiments.morae_slp.wrist_chart_pilot import (
    EMA_DECAY, EXPRESSION_WEIGHT, batch_pose, batch_text, cache_text, encode_chart,
    feature_parents, from_pose, inverse, make_condition, make_probe_model, predict, product,
    sample, score_arm)
from methods.morae_slp.layers import init_weights
from methods.morae_slp.method import Method
from methods.morae_slp.stages import atomic_save
from methods.morae_slp.training import lr_factor
from slp import geometry as geom
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk
from slp.tracking.run import RunContext
from slp.utils.git import git_info


@torch.no_grad()
def teacher_features(encoder_space, data, device, batch=32):
    """Per-clip [T, 768] frame features (bf16, CPU) of a frozen encoder."""
    out = [None] * len(data)
    order = np.argsort([len(p) for p in data])
    for s in range(0, len(order), batch):
        idx = order[s:s + batch].tolist()
        pose, valid = batch_pose(data, idx, device)
        lengths = valid.sum(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = encoder_space.features(pose.float(), lengths)
        for k, i in enumerate(idx):
            out[i] = h[k, :lengths[k]].to(torch.bfloat16).cpu()
    return out


def scale_pool(x, valid, t):
    """Noise-matched temporal pooling: centred moving average over a window of (1-t)*L valid frames
    (t=0 noise -> whole-clip mean, t=1 data -> frame-wise). x [B,T,D], valid [B,T], t [B]."""
    B, T, _ = x.shape
    L = valid.sum(-1, keepdim=True).long().clamp_min(1)                     # [B,1]
    m = ((1 - t)[:, None] * L).round().long().clamp(1) .clamp(max=L)        # [B,1]
    f = torch.arange(T, device=x.device)[None]                               # [1,T]
    lo = (f - m // 2).clamp(min=0)
    hi = torch.minimum(lo + m, L)
    lo = (hi - m).clamp(min=0)
    c = torch.cat((torch.zeros_like(x[:, :1]), (x * valid[..., None]).cumsum(1)), 1)
    gather = lambda idx: torch.gather(c, 1, idx[..., None].expand(-1, -1, x.shape[-1]))
    return (gather(hi) - gather(lo)) / (hi - lo).clamp_min(1)[..., None]


def train_arm(text, data, feats, parents, fk, hand_mean, args, lam, pool=False):
    device = torch.device(fk.device)
    torch.manual_seed(args.seed)
    model = make_probe_model("endpoint", text[0].shape[-1], device)
    width = model.inp.out_features
    proj = nn.Sequential(nn.Linear(width, 1024), nn.SiLU(), nn.Linear(1024, 1024), nn.SiLU(),
                         nn.Linear(1024, feats[0].shape[-1] if feats else 768)).to(device)
    store = {}
    hook = model.blocks[args.repa_block].register_forward_hook(lambda m, i, o: store.__setitem__("h", o))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters()) + (list(proj.parameters()) if lam > 0 else [])
    opt = torch.optim.AdamW(params, lr=3e-4, betas=(.9, .99), weight_decay=1e-5, fused=True)
    generator = torch.Generator(device=device).manual_seed(args.seed + 10)
    rng = np.random.default_rng(args.seed + 1)
    batches = []
    order = np.argsort([len(p) for p in data])
    buckets = np.array_split(order, min(12, len(order)))
    started = time.perf_counter()
    log = []
    for step in range(args.updates):
        if not batches:
            for bucket in buckets:
                perm = rng.permutation(bucket)
                batches.extend(perm[i:i + args.batch] for i in range(0, len(perm), args.batch))
            rng.shuffle(batches)
        indices = batches.pop()
        pose, valid = batch_pose(data, indices, device)
        emb, mask = batch_text(text, indices, device)
        b = len(indices)
        t = torch.rand(b, device=device, generator=generator)
        local0 = geom.uniform_hemisphere((*pose.shape[:2], 41), device, generator)
        local1 = from_pose(pose, fk, hand_mean)
        q0, q1 = (encode_chart(x, parents, "local") for x in (local0, local1))
        omega = geom.quat_to_aa(product(inverse(q0), q1))
        qt = product(q0, geom.aa_to_quat(t[:, None, None, None] * omega))
        e0 = torch.randn((*pose.shape[:2], 10), device=device, generator=generator)
        et = e0 + t[:, None, None] * (pose[..., 123:] - e0)
        drop = torch.rand(b, device=device, generator=generator) < .10
        cond = make_condition(model, emb, mask, drop, device)
        output = predict(model, qt, et, t, valid, cond, device)
        target_rot = geom.matrix_to_6d(geom.quat_to_matrix(q1)).flatten(-2)
        rot_err = (output[..., :246] - target_rot).square().mean(-1)
        expr_err = (output[..., 246:] - pose[..., 123:]).square().mean(-1)
        flow = ((rot_err + EXPRESSION_WEIGHT * expr_err) * valid).sum() / valid.sum()
        loss = flow
        align = torch.zeros((), device=device)
        if lam > 0:
            target = nn.utils.rnn.pad_sequence([feats[i] for i in indices], batch_first=True)
            target = target.to(device).float()
            z = proj(store["h"].float())[:, :target.shape[1]]
            if pool:
                z, target = scale_pool(z, valid, t), scale_pool(target, valid, t)
            cos = F.cosine_similarity(z, target, dim=-1)
            align = -(cos * valid).sum() / valid.sum()
            loss = loss + lam * align
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 3e-4 * lr_factor(step, min(120, args.updates // 5), args.updates, .10)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()],
                                 1 - EMA_DECAY)
        if (step + 1) % 500 == 0 or step + 1 == args.updates:
            row = dict(step=step + 1, flow=float(flow), align=float(align),
                       seconds=round(time.perf_counter() - started, 1))
            log.append(row)
            print(json.dumps(row), flush=True)
    hook.remove()
    return ema, log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=8000)
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--repa-block", type=int, default=1)
    p.add_argument("--arms", nargs="+",
                   default=["control", "repa_jepa", "repa_jepa_ms", "align_x1", "repa_random"])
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
    train, dev = (load_sign_smplx_split(cfg, s) for s in ("train", "val"))
    dev_ids = choose(cfg, dev, args.clips)
    items = [dev.inputs[i] for i in dev_ids]
    refs = [dev.targets[i] for i in dev_ids]
    data = [torch.from_numpy(train.targets[i]) for i in range(len(train.inputs))]
    plan = {"research_only": True, "split": "val", "source": str(run), "git": git_info(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "dev_ids": [r["name"] for r in items]}
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    baseline = Method(cfg, RunContext(run, args.seed, logging.getLogger("frozen")))
    baseline.load_checkpoint(run / "checkpoints/model.pt")
    text_train, _ = cache_text(baseline, train.inputs)
    text_dev, lengths = cache_text(baseline, items)
    space = baseline.space.eval()
    feats = {}
    if {"repa_jepa", "repa_jepa_ms"} & set(args.arms):
        feats["repa_jepa"] = feats["repa_jepa_ms"] = teacher_features(space, data, fk.device)
    if "align_x1" in args.arms:  # deep-supervision control: align to the target pose itself (6D + expr)
        feats["align_x1"] = []
        with torch.no_grad():
            for pose in data:
                x = pose.to(fk.device)[None]
                r = geom.matrix_to_6d(geom.quat_to_matrix(from_pose(x, fk, hand_mean))).flatten(-2)
                feats["align_x1"].append(torch.cat((r, x[..., 123:]), -1)[0].to(torch.bfloat16).cpu())
    if "repa_random" in args.arms:
        rnd = copy.deepcopy(space)
        torch.manual_seed(1234)
        init_weights(rnd.encoder)
        feats["repa_random"] = teacher_features(rnd, data, fk.device)
        del rnd
    # V3 reference on the same clips
    v3 = np.load(run / "sweep/rk45_w1.5_tau0.7/predictions.npz")
    del baseline, space
    torch.cuda.empty_cache()
    labels = [group("phoenix", r["name"]) for r in items]
    ref_kin = soke_kinematics(refs)
    results, by_arm = {}, {}
    v3_pred = [v3[r["name"].replace("/", "__")] for r in items]
    v3_rows = score_arm(v3_pred, refs, fk, hand_mean, parents)
    by_arm["v3"] = {"5": {k: np.array([r[k] for r in v3_rows]) for k in v3_rows[0]}}
    results["v3"] = {"note": "V3 dev predictions (rk45 w1.5 tau0.7, own predicted lengths)",
                     "means": {"5": {k: float(v.mean()) for k, v in by_arm["v3"]["5"].items()}},
                     "speed": {k: float(v.mean() / ref_kin[k].mean()) for k, v in soke_kinematics(v3_pred).items()}}
    for arm in args.arms:
        lam = 0.0 if arm == "control" else args.lam
        print("arm", arm, "lambda", lam, flush=True)
        model, log = train_arm(text_train, data, feats.get(arm), parents, fk, hand_mean, args, lam,
                               pool=arm.endswith("_ms"))
        atomic_save(model.state_dict(), args.output / f"{arm}_ema.pt")
        metrics, speed = {}, {}
        for steps in (5, 20):
            outs = sample(model, text_dev, items, lengths, "local", fk, hand_mean, parents,
                          args.seed, steps, "endpoint")
            rows = score_arm(outs, refs, fk, hand_mean, parents)
            metrics[str(steps)] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
            speed[str(steps)] = {k: float(v.mean() / ref_kin[k].mean()) for k, v in soke_kinematics(outs).items()}
            if steps == 5:
                np.savez_compressed(args.output / f"{arm}_pred5.npz",
                                    **{r["name"].replace("/", "__"): o for r, o in zip(items, outs)})
            np.savez_compressed(args.output / f"{arm}_{steps}.npz",
                                **{k: v for k, v in metrics[str(steps)].items()},
                                keys=[r["name"] for r in items], lengths=lengths)
        by_arm[arm] = metrics
        results[arm] = {"log": log, "speed": speed,
                        "means": {n: {k: float(v.mean()) for k, v in m.items()} for n, m in metrics.items()}}
        for ref in ("control", "v3"):
            if ref in by_arm and ref != arm:
                results[arm][f"delta_vs_{ref}"] = {
                    n: {k: [float(x) for x in cluster_bootstrap_ci(v - by_arm[ref].get(n, by_arm[ref]["5"])[k], labels, n_boot=4000)[:3]]
                        for k, v in m.items() if k in by_arm[ref]["5"]} for n, m in metrics.items()}
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(arm, json.dumps(results[arm]["means"]), json.dumps(speed), flush=True)


if __name__ == "__main__":
    main()
