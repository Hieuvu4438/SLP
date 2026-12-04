"""V5 P1b (research only, dev): transplant the metric-Bayes target loss (M3) onto the SignNMFlow replica.

Both arms start from the same replica checkpoint and are fine-tuned for the same number of steps with
the same data order, noise and optimiser; arm `m3` adds
    mu * [ mean_j |b_hat - b| (12 body pts rel. pelvis) + 1/2 sum_h ( mean_k |h_hat - h| (21 pts rel. wrist)
                                                       + omega * PA(h_hat, h) ) ]   (unsquared, cm)
on the predicted target x1_hat (decoded with the replica codec, points from slp.skeleton_fk), every 2nd
frame. mu is set once, after `--calib` steps, so that mu*metric = rho * replica flow loss (rho = 4, the
ratio of the PHOENIX/CSL pilots at mu = 0.03). Evaluation: the replica's own predict() (predicted
lengths, 5-step sampler, seed 0) on the WHOLE dev split, SOKE evaluator, paired bootstrap between arms.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from methods.signmflow import geometry as G
from methods.signmflow.data import MotionTextDataset, collate
from methods.signmflow.flow import _masked_mse, sample_source
from methods.signmflow.method import Method
from methods.signmflow.paths import path_point
from methods.signmflow.training import cosine_lambda
from slp.config import load_yaml
from slp.data import load_dataset
from slp.evaluation.metrics import soke_kinematics, soke_protocol_scores
from slp.skeleton_fk import SkeletonFK
from slp.tracking.run import RunContext

RUNS = {"csl": "outputs/runs/signmflow_v2_main_csl_smplx/signmflow/seed0_20261116-185337-969580",
        "phoenix": "outputs/runs/signmflow_v2_main_phoenix_smplx/signmflow/seed0_20261116-185137-965824",
        "how2sign": "outputs/runs/signmflow_v2_main_how2sign_smplx_soke/signmflow/seed0_20261118-125753-011324"}


def procrustes_l1(x, y):
    xm, ym = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    u, sv, vt = torch.linalg.svd(xm.transpose(1, 2) @ ym)
    d = torch.ones_like(sv)
    d[:, -1] = torch.sign(torch.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
    r = vt.transpose(1, 2) @ torch.diag_embed(d) @ u.transpose(1, 2)
    scale = (sv * d).sum(-1) / xm.square().sum((1, 2)).clamp_min(1e-12)
    return (scale[:, None, None] * (xm @ r.transpose(1, 2)) - ym).norm(dim=-1).mean(-1)


def points(fkx, feats):
    out = fkx.from_features(feats)
    body = out["body"] - out["pelvis"][:, None]
    hands = torch.stack((out["lhand"] - out["lhand"][:, :1], out["rhand"] - out["rhand"][:, :1]), 1)
    return body, hands


def metric_cost(fkx, codec, x_hat, e_hat, x1, e1, sub, omega):
    """Per-frame unsquared SOKE cost (cm) summed over the selected frames."""
    fh = codec.decode(x_hat[sub].float(), e_hat[sub].float())
    with torch.no_grad():
        bt, ht = points(fkx, codec.decode(x1[sub].float(), e1[sub].float()))
    bh, hh = points(fkx, fh)
    body = (bh - bt).norm(dim=-1).mean(-1)
    hand = (hh - ht).norm(dim=-1).mean(-1).mean(-1)
    pa = procrustes_l1(hh.flatten(0, 1), ht.flatten(0, 1)).view(-1, 2).mean(-1)
    return 100 * (body + hand + omega * pa).sum()


def finetune(m, ds, args, use_m3, log):
    gen, corr, spec, codec, dev = m.gen, m.corr, m.spec, m.codec, m.device
    gen.to(dev).train()
    fkx = SkeletonFK().to(dev)
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, generator=g, collate_fn=collate,
                        num_workers=4, drop_last=True)
    opt = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(args.steps, args.warmup))
    mu, calib = (0.0 if not use_m3 else None), []
    step, it, rows, t0 = 0, iter(loader), [], time.time()
    while step < args.steps:
        try:
            feats, mask, texts, srcs = next(it)
        except StopIteration:
            it = iter(loader)
            feats, mask, texts, srcs = next(it)
        B = feats.shape[0]
        n_frames = mask.sum().to(dev)
        acc = {"flow": 0.0, "metric": 0.0}
        for s0 in range(0, B, args.micro):
            mm = mask[s0:s0 + args.micro]
            T = int(mm.sum(1).max())
            f = feats[s0:s0 + args.micro, :T].to(dev)
            mm = mm[:, :T].to(dev)
            x1, e1 = codec.encode(f)
            text, pad = gen.encode_text(texts[s0:s0 + args.micro], srcs[s0:s0 + args.micro], dev)
            b = x1.shape[0]
            x0 = sample_source(spec, (b, T, x1.shape[2]), dev)
            e0 = torch.randn_like(e1)
            t = torch.rand(b, device=dev)
            with torch.no_grad():
                x_t = G.normalize(path_point(spec.path, x0, x1, t[:, None, None, None], corr))
            e_t = (1 - t[:, None, None]) * e0 + t[:, None, None] * e1
            pose, expr = gen(x_t, e_t, t, text, pad, ~mm)
            x_hat = G.normalize(pose)
            flow = (spec.w_pose * _masked_mse(x_hat, x1, mm, spec.reduction, n_frames)
                    + spec.w_expr * _masked_mse(expr, e1, mm, spec.reduction, n_frames))
            l_len = gen.length_loss(gen.predict_log_length(text, pad), mm.sum(1)) * (b / B)
            loss = flow + l_len
            if use_m3:
                sub = mm.clone()
                sub[:, 1::2] = False
                cost = metric_cost(fkx, codec, x_hat, expr, x1, e1, sub, args.omega) / (n_frames / 2)
                acc["metric"] += float(cost.detach())
                if mu is not None and mu > 0:
                    loss = loss + mu * cost
            acc["flow"] += float(flow.detach())
            loss.backward()
        if len(calib) < args.calib:        # calibration batches: no update in EITHER arm (same data order)
            calib.append((acc["flow"], acc["metric"]))
            if use_m3 and len(calib) == args.calib:
                fl, me = np.mean(calib, 0)
                mu = args.rho * fl / me
                log(f"m3: mu set to {mu:.5f} (flow {fl:.4f}, metric {me:.3f} cm)")
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 250 == 0 or step == args.steps:
            row = {"step": step, **acc, "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            log(json.dumps(row))
    gen.eval()
    return rows, mu


def score(preds, refs):
    s = soke_protocol_scores(preds, refs)
    k, kt = soke_kinematics(preds), soke_kinematics(refs)
    return {"body": s["jpe_body"], "hand": (s["jpe_lhand"] + s["jpe_rhand"]) / 2,
            "pa_hand": (s["pa_lhand"] + s["pa_rhand"]) / 2, "pa_body_ua": s["pa_body_ua"],
            "sp_b": k["body_speed"] / kt["body_speed"].mean(), "sp_h": k["hand_speed"] / kt["hand_speed"].mean()}


def ci(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", choices=tuple(RUNS), default="csl")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--micro", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--rho", type=float, default=4.0)
    p.add_argument("--omega", type=float, default=4.0)
    p.add_argument("--calib", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=0, help="debug: score only the first N dev clips")
    p.add_argument("--arms", nargs="+", default=["base", "m3"])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("p1b").info
    run = Path(RUNS[args.data])
    cfg = load_yaml(run / "config.yaml")
    cfg["method"]["device"] = "cuda"
    splits = load_dataset(cfg)
    val = splits.val
    n = args.eval_limit or len(val)
    refs = [np.asarray(val.targets[i]) for i in range(n)]
    names = [val.inputs[i]["name"] for i in range(n)]
    (args.output / "plan.json").write_text(json.dumps({"research_only": True, "split": "val", "run": str(run),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=2))
    res, per = {}, {}
    rng = np.random.default_rng(0)
    for arm in args.arms:
        ctx = RunContext(args.output / arm, 0, logging.getLogger(arm))
        (args.output / arm).mkdir(exist_ok=True)
        m = Method(cfg, ctx)
        m.load(run / "checkpoints")
        if arm != "orig":
            tr, _ = m._train_caches(splits.train, splits.val)
            rows, mu = finetune(m, MotionTextDataset(tr), args, arm == "m3", log)
        else:
            rows, mu = [], None
        preds = m.predict(val.inputs[:n])
        sc = score(preds, refs)
        per[arm] = sc
        res[arm] = {"log": rows, "mu": mu, "n": n,
                    "means": {k: float(v.mean()) for k, v in sc.items()},
                    "len_ratio": float(np.mean([len(a) / len(b) for a, b in zip(preds, refs)]))}
        if "base" in per and arm != "base":
            res[arm]["delta_vs_base"] = {k: ci(sc[k] - per["base"][k], rng) for k in ("body", "hand", "pa_hand", "pa_body_ua")}
        np.savez_compressed(args.output / f"{arm}_perclip.npz", names=np.array(names), **sc)
        (args.output / "results.json").write_text(json.dumps(res, indent=2))
        log(f"{arm}: " + json.dumps(res[arm]["means"]) + " " + json.dumps(res[arm].get("delta_vs_base", {})))
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
