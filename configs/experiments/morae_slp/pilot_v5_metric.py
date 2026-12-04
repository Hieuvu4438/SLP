"""V5 pilot round 4 (research only, dev): metric-Bayes target prediction.

Single-sample DTW-JPE accumulates, along the DTW path, the per-frame cost
  c(y_hat, y) = mean_j ||b_hat_j - b_j||  (12 body points rel. pelvis)
             + mean over hands of mean_k ||(h_hat_k - h_hat_0) - (h_k - h_0)||   (21 points rel. wrist),
an UNSQUARED Euclidean cost whose per-frame Bayes estimator is the spatial median of the points, not the
mean learnt by 6D MSE. Arms (same data / text / noise / budget):
  x1      6D MSE (control)
  fk_sq   6D MSE + mu * squared joint-space error   (conditional mean in metric space)
  fk_l1   6D MSE + mu * unsquared joint-space error (spatial median = per-frame Bayes estimator)
Points from slp.skeleton_fk.SkeletonFK (exact sparse SMPL-X FK of the SOKE evaluator), expr ignored.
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
from configs.experiments.morae_slp.pilot_v5_geometry import kappa, net, sample
from configs.experiments.morae_slp.wrist_chart_pilot import (
    EMA_DECAY, EXPRESSION_WEIGHT, batch_pose, batch_text, cache_text, encode_chart, feature_parents,
    from_pose, inverse, make_condition, make_probe_model, product, score_arm)
from methods.morae_slp.method import Method
from methods.morae_slp.stages import atomic_save
from methods.morae_slp.training import lr_factor
from slp import geometry as geom
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk
from slp.skeleton_fk import SkeletonFK
from slp.tracking.run import RunContext

def metric_points(fkx, R, pilot_hm):
    """R [N,41,3,3] pilot-chart rotations (axis-angle = raw + pilot_hm, see wrist_chart_pilot.from_pose)
    -> true physical rotations (raw + SkeletonFK.hand_mean) -> body rel. pelvis [N,12,3] and hands rel.
    wrist [N,2,21,3] in metres (checked: hands equal SkeletonFK.from_features to 1.5e-7 m)."""
    aa = geom.matrix_to_aa(R).flatten(-2) - pilot_hm + fkx.hand_mean.flatten()
    out = fkx(geom.aa_to_matrix(aa.reshape(-1, 41, 3)))
    body = out["body"] - out["pelvis"][:, None]
    hands = torch.stack((out["lhand"] - out["lhand"][:, :1], out["rhand"] - out["rhand"][:, :1]), 1)
    return body, hands


def procrustes_l1(x, y):
    """Mean unsquared error after per-set similarity alignment of x onto y (SOKE PA-JPE).
    x, y [N,K,3] -> [N]. Differentiable (SVD)."""
    xm, ym = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    h = xm.transpose(1, 2) @ ym
    u, sv, vt = torch.linalg.svd(h)
    d = torch.ones_like(sv)
    d[:, -1] = torch.sign(torch.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
    r = vt.transpose(1, 2) @ torch.diag_embed(d) @ u.transpose(1, 2)
    scale = (sv * d).sum(-1) / xm.square().sum((1, 2)).clamp_min(1e-12)
    aligned = scale[:, None, None] * (xm @ r.transpose(1, 2))
    return (aligned - ym).norm(dim=-1).mean(-1)


def palm_frame(h):
    """Palm orientation frame from 21 wrist-relative hand points (OpenPose order) -> [N,3,3] in SO(3).
    x: wrist -> middle MCP, z: palm normal from (middle MCP, index MCP - pinky MCP), y = z x x."""
    a = h[:, 9] - h[:, 0]
    b = h[:, 5] - h[:, 17]
    x = torch.nn.functional.normalize(a, dim=-1)
    z = torch.nn.functional.normalize(torch.cross(a, b, dim=-1), dim=-1)
    y = torch.cross(z, x, dim=-1)
    return torch.stack((x, y, z), -1)


def build_model(text_dim, device, width, depth):
    """Endpoint DiT of the given size (make_probe_model is 6 x 256); bias = 6D identity."""
    from methods.morae_slp.dit import LatentDiT
    if (width, depth) == (256, 6):
        return make_probe_model("endpoint", text_dim, device)
    model = LatentDiT(256, text_dim, width=width, depth=depth, heads=width // 64, ff=4 * width,
                      dropout=0.0).to(device)
    identity = torch.eye(3, device=device).expand(41, -1, -1)
    with torch.no_grad():
        model.final.linear.bias[:246].copy_(geom.matrix_to_6d(identity).flatten())
    return model


def train(text, data, parents, fk, hand_mean, args, mode, fkx):
    device = torch.device(fk.device)
    torch.manual_seed(args.seed)
    model = build_model(text[0].shape[-1], device, args.width, args.depth)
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
        k = kappa(torch.rand(b, device=device, generator=gen), args.shift)
        local0 = geom.uniform_hemisphere((*pose.shape[:2], 41), device, gen)
        q0, q1 = (encode_chart(x, parents, "local") for x in (local0, from_pose(pose, fk, hand_mean)))
        omega = geom.quat_to_aa(product(inverse(q0), q1))
        qt = product(q0, geom.aa_to_quat(k[:, None, None, None] * omega))
        e0 = torch.randn((*pose.shape[:2], 10), device=device, generator=gen)
        et = e0 + k[:, None, None] * (pose[..., 123:] - e0)
        drop = torch.rand(b, device=device, generator=gen) < .10
        cond = make_condition(model, emb, mask, drop, device)
        out = net(model, qt, et, k, valid, cond, device)
        target = geom.matrix_to_6d(geom.quat_to_matrix(q1)).flatten(-2)
        frame = ((out[..., :246] - target).square().mean(-1)
                 + EXPRESSION_WEIGHT * (out[..., 246:] - pose[..., 123:]).square().mean(-1))
        loss = (frame * valid).sum() / valid.sum()
        metric = torch.zeros((), device=device)
        if mode != "x1":
            sub = valid.clone()
            sub[:, 1::2] = False                                  # every 2nd frame
            Rh = geom.rotation_6d_to_matrix(out[..., :246][sub].float().reshape(-1, 41, 6))
            with torch.no_grad():
                Rt = geom.quat_to_matrix(q1[sub])
                bt, ht = metric_points(fkx, Rt, hand_mean)
            bh, hh = metric_points(fkx, Rh, hand_mean)
            if mode == "pq":
                # phonological-quotient risk: location/body (R^3) + palm orientation (SO(3), chordal,
                # unsquared, cm-scaled) + handshape (Kendall shape space via Procrustes), per hand
                db = (bh - bt).norm(dim=-1).mean(-1)
                hf, tf = hh.flatten(0, 1).float(), ht.flatten(0, 1).float()
                ori = (palm_frame(hf) - palm_frame(tf)).flatten(1).norm(dim=-1)
                pa = procrustes_l1(hf, tf)
                dh = (args.ori_weight * ori / 100 + args.pa_weight * pa).view(-1, 2).mean(-1)
            elif mode.startswith("fk_l1"):
                db = (bh - bt).norm(dim=-1).mean(-1)
                dh = (hh - ht).norm(dim=-1).mean(-1).mean(-1)
                if mode.endswith("pa"):        # + Bayes risk of the PA-hand column (Procrustes per hand)
                    pa = procrustes_l1(hh.flatten(0, 1).float(), ht.flatten(0, 1).float())
                    dh = dh + args.pa_weight * pa.view(-1, 2).mean(-1)
            else:
                db = (bh - bt).square().sum(-1).mean(-1) * 100      # metres^2 -> comparable scale
                dh = (hh - ht).square().sum(-1).mean(-1).mean(-1) * 100
            metric = 100 * (db + dh).mean()                         # cm (l1) / scaled cm^2-ish (sq)
            loss = loss + args.mu * metric
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 3e-4 * lr_factor(step, min(120, args.updates // 5), args.updates, .10)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()], 1 - EMA_DECAY)
        if (step + 1) % 1000 == 0 or step + 1 == args.updates:
            row = dict(step=step + 1, loss=float(loss.detach()), metric=float(metric.detach()),
                       seconds=round(time.perf_counter() - started, 1))
            log.append(row)
            print(json.dumps(row), flush=True)
    return ema, log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=8000)
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shift", type=float, default=1.0)
    p.add_argument("--mu", type=float, default=0.1)
    p.add_argument("--ori-weight", type=float, default=7.0, help="cm per unit chordal palm-frame error")
    p.add_argument("--pa-weight", type=float, default=4.0,
                   help="PA-hand cost is ~4-5x smaller than JPE-hand cost; 4 balances the two columns")
    p.add_argument("--modes", nargs="+", default=["x1", "fk_sq", "fk_l1"])
    p.add_argument("--data", choices=("phoenix", "csl", "how2sign"), default="phoenix")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    logging.basicConfig(level=logging.INFO)
    fk = default_fk("cuda")
    if fk.mean is None:
        fk._load_stats()
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    name, seed_dir, _ = RUNS[("phoenix", "csl", "how2sign").index(args.data)]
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
    labels = [group(cfg["data"]["source"], r["name"]) for r in items]
    ref_kin = soke_kinematics(refs)
    results, by_arm = {}, {}
    fkx = SkeletonFK().to(fk.device)
    for arm in args.modes:
        print("arm", arm, flush=True)
        model, log = train(text_tr, data, parents, fk, hand_mean, args, arm, fkx)
        atomic_save(model.state_dict(), args.output / f"{arm}_ema.pt")
        metrics, speed = {}, {}
        for steps in (3, 5, 20):
            outs = sample(model, text_dev, items, lengths, parents, fk, hand_mean, args.seed, steps, False, args.shift)
            rows = score_arm(outs, refs, fk, hand_mean, parents)
            metrics[str(steps)] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
            speed[str(steps)] = {k: float(v.mean() / ref_kin[k].mean()) for k, v in soke_kinematics(outs).items()}
            if steps == 5:
                np.savez_compressed(args.output / f"{arm}_pred5.npz",
                                    **{r["name"].replace("/", "__"): o for r, o in zip(items, outs)})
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
