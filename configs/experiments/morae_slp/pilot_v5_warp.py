"""V5 pilot round 3 (PHOENIX dev, research only): warp-tolerant target prediction.

Hypothesis: the x1 (endpoint) head trained with frame-wise MSE learns E[x1 | x_t, c], which also
averages over the *timing* uncertainty of the posterior at high noise. Single-sample DTW-JPE is
time-warp invariant, so its Bayes estimator is a DTW barycentre, not the frame-wise mean. Replace the
frame-wise loss at high noise by a banded soft-DTW divergence whose band grows with the noise level:

  L = kappa * MSE(x1_hat, x1) + (1 - kappa) * lam * D_sdtw^band(x1_hat, x1) / T,
  band(kappa) = max(2, round(beta * (1 - kappa) * T)),
  D(a, b) = S(a, b) - S(a, a)/2 - S(b, b)/2   (soft-DTW divergence, Blondel et al. 2021).

Features for the DTW cost: per-frame 6D rotations + expression (the head's own output space),
cost = mean squared difference, 2x temporal subsampling inside the loss. Arms: x1 (control) and
warp (beta in --betas). Same data / text / noise / budget / clips as the other V5 pilots.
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
from slp.tracking.run import RunContext

BIG = 1e6


def soft_dtw(cost, lengths, band, gamma):
    """Banded soft-DTW value per sequence. cost [B,T,T] (rows: a, cols: b), equal valid lengths
    `lengths` [B], band [B] (|i-j| <= band), gamma [B]. Anti-diagonal recursion, autograd-friendly."""
    B, T, _ = cost.shape
    dev = cost.device
    i = torch.arange(T, device=dev)
    inside = ((i[None, :, None] - i[None, None, :]).abs() <= band[:, None, None]) \
        & (i[None, :, None] < lengths[:, None, None]) & (i[None, None, :] < lengths[:, None, None])
    c = torch.where(inside, cost, torch.full_like(cost, BIG))
    g = gamma[:, None]
    # R on diagonal d (i + j = d, 0-based) indexed by i; entries outside the matrix are BIG.
    prev2 = None
    prev1 = torch.full((B, T), BIG, device=dev)
    prev1[:, 0] = c[:, 0, 0]
    out = torch.full((B,), 0.0, device=dev)
    out = torch.where(lengths == 1, prev1[:, 0], out)
    for d in range(1, 2 * T - 1):
        ii = i
        jj = d - i
        ok = (jj >= 0) & (jj < T)
        cd = c[:, ii, jj.clamp(0, T - 1)]
        cd = torch.where(ok[None], cd, torch.full_like(cd, BIG))
        up = torch.cat((torch.full((B, 1), BIG, device=dev), prev1[:, :-1]), 1)       # (i-1, j)
        left = prev1                                                                    # (i, j-1)
        if prev2 is None:
            diag = torch.full((B, T), BIG, device=dev)
        else:
            diag = torch.cat((torch.full((B, 1), BIG, device=dev), prev2[:, :-1]), 1)  # (i-1, j-1)
        stack = torch.stack((up, left, diag), -1)
        soft = -g * torch.logsumexp(-stack / g[..., None], -1)
        cur = torch.where(ok[None], cd + soft, torch.full_like(cd, BIG)).clamp(max=BIG)
        end = (2 * (lengths - 1) == d)
        if end.any():
            out = torch.where(end, cur.gather(1, (lengths - 1)[:, None])[:, 0], out)
        prev2, prev1 = prev1, cur
    return out


def sdtw_divergence(a, b, lengths, band):
    """a, b [B,T,D]. Mean-squared per-frame cost; gamma = 0.05 * mean aligned-diagonal cost."""
    def cost(x, y):
        return torch.cdist(x, y).square() / x.shape[-1]
    cab, caa, cbb = cost(a, b), cost(a, a), cost(b, b)
    T = a.shape[1]
    valid = torch.arange(T, device=a.device)[None] < lengths[:, None]
    diag_cost = (cab.diagonal(dim1=1, dim2=2) * valid).sum(1) / lengths
    gamma = (0.05 * diag_cost.detach()).clamp_min(1e-4)
    return (soft_dtw(cab, lengths, band, gamma) - .5 * soft_dtw(caa, lengths, band, gamma)
            - .5 * soft_dtw(cbb, lengths, band, gamma))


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


def train(text, data, parents, fk, hand_mean, args, beta):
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
        target = torch.cat((geom.matrix_to_6d(geom.quat_to_matrix(q1)).flatten(-2), pose[..., 123:]), -1)
        w = torch.ones(target.shape[-1], device=device)
        w[246:] = EXPRESSION_WEIGHT * 246 / 10        # same channel balance as the MSE below
        frame = ((out[..., :246] - target[..., :246]).square().mean(-1)
                 + EXPRESSION_WEIGHT * (out[..., 246:] - target[..., 246:]).square().mean(-1))
        mse_each = (frame * valid).sum(1) / valid.sum(1)
        warp = torch.zeros_like(mse_each)
        if beta > 0:
            sel = k < args.kmax
            if sel.any():
                L = valid[sel].sum(1)
                sub_o = (out[sel] * w.sqrt())[:, ::2]
                sub_t = (target[sel] * w.sqrt())[:, ::2]
                Ls = (L + 1) // 2
                Tm = int(Ls.max())
                band = (beta * (1 - k[sel]) * Ls).round().long().clamp(min=2)
                div = sdtw_divergence(sub_o[:, :Tm].float(), sub_t[:, :Tm].float(), Ls, band) / Ls
                warp[sel] = div
        kk = k if beta > 0 else torch.ones_like(k)
        sel_mask = (k < args.kmax).float() if beta > 0 else torch.zeros_like(k)
        # below kmax: kappa*MSE + (1-kappa)*lam*warp ; above: plain MSE
        per = torch.where(sel_mask > 0, kk * mse_each + (1 - kk) * args.lam * warp, mse_each)
        loss = per.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 3e-4 * lr_factor(step, min(120, args.updates // 5), args.updates, .10)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()], 1 - EMA_DECAY)
        if (step + 1) % 500 == 0 or step + 1 == args.updates:
            row = dict(step=step + 1, mse=float(mse_each.mean()), warp=float(warp.mean()),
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
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--kmax", type=float, default=0.6, help="soft-DTW only for kappa below this")
    p.add_argument("--betas", nargs="+", type=float, default=[0.0, 0.15])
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
    for beta in args.betas:
        arm = "x1" if beta == 0 else f"warp{beta:g}"
        print("arm", arm, flush=True)
        model, log = train(text_tr, data, parents, fk, hand_mean, args, beta)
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
