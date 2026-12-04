"""V5 P2-lite (research only, dev): SignNMFlow trained FROM SCRATCH with the metric-space target risk (M3),
on the replica's exact recipe (same resolved config, seed, data order, 300-epoch cosine schedule; prototypes
and correction net re-used from the replica run). Stop externally after `generator_ep{K}.pt` exists and
compare with the replica's own checkpoint of the same epoch (`eval` sub-command).

  train: python -m configs.experiments.morae_slp.run_signmflow_m3 train --out <dir> [--mu 1.9]
  eval : python -m configs.experiments.morae_slp.run_signmflow_m3 eval --out <dir> --epoch 50

M3 on the predicted target x1_hat (every 2nd frame), unsquared, cm:
  mean_j |b_hat-b| (12 body pts rel. pelvis) + 1/2 sum_h ( mean_k |h_hat-h| (21 pts rel. wrist) + 4 PA_h )
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import torch

import methods.signmflow.training as T
from configs.experiments.morae_slp.pilot_v5_replica_m3 import metric_cost, score, ci
from methods.signmflow import geometry as G
from methods.signmflow.flow import _masked_mse, sample_source
from methods.signmflow.method import Method
from methods.signmflow.paths import path_point
from slp.config import load_yaml
from slp.data import load_dataset
from slp.skeleton_fk import SkeletonFK
from slp.tracking.run import RunContext

REPLICA = Path("outputs/runs/signmflow_v2_main_csl_smplx/signmflow/seed0_20261116-185337-969580")


def make_m3_flow_loss(codec, mu, omega, device):
    fkx = SkeletonFK().to(device)

    def flow_loss(gen, corr, spec, x1, e1, mask, text, text_pad, denom=None):
        assert spec.prediction == "target" and spec.on_manifold
        B, Tn = x1.shape[:2]
        dev = x1.device
        x0 = sample_source(spec, (B, Tn, x1.shape[2]), dev)
        e0 = torch.randn_like(e1)
        t = torch.rand(B, device=dev)
        with torch.no_grad():
            x_t = G.normalize(path_point(spec.path, x0, x1, t[:, None, None, None], corr))
        e_t = (1 - t[:, None, None]) * e0 + t[:, None, None] * e1
        pose, expr = gen(x_t, e_t, t, text, text_pad, ~mask)
        x_hat = G.normalize(pose)
        lp = _masked_mse(x_hat, x1, mask, spec.reduction, denom)
        le = _masked_mse(expr, e1, mask, spec.reduction, denom)
        sub = mask.clone()
        sub[:, 1::2] = False
        n = (mask.sum() if denom is None else denom) / 2
        lm = metric_cost(fkx, codec, x_hat, expr, x1, e1, sub, omega) / n
        loss = spec.w_pose * lp + spec.w_expr * le + mu * lm
        return loss, {"loss_pose": lp.detach(), "loss_expr": le.detach(), "loss_m3": lm.detach()}

    return flow_loss


def load_cfg():
    cfg = load_yaml(REPLICA / "config.yaml")
    cfg["method"]["device"] = "cuda"
    return cfg


def train(args):
    cfg = load_cfg()
    ck = REPLICA / "checkpoints"
    cfg["method"]["init"] = {"prototypes": str(ck / "prototypes.pt"), "correction": str(ck / "correction_final.pt")}
    if args.smoke:
        cfg["method"]["debug_limit"] = 64
        cfg["method"]["generator"]["epochs"] = 1
    import random
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"research_only": True, "replica": str(REPLICA), "mu": args.mu,
                                               "omega": args.omega, "seed": 0}, indent=2))
    logging.basicConfig(level=logging.INFO)
    ctx = RunContext(out, 0, logging.getLogger("signmflow_m3"))
    m = Method(cfg, ctx)
    m._setup()
    T.flow_loss = make_m3_flow_loss(m.codec, args.mu, args.omega, m.device)   # training.py's reference
    splits = load_dataset(cfg)
    m.fit(splits.train, splits.val)


def cont(args):
    """M3 as a warm-up curriculum: resume the M3 run's epoch-K weights and finish the SAME 300-epoch cosine
    schedule with the replica's plain loss (mu = 0). The ep-K file has no optimiser state, so AdamW restarts
    with a 200-step linear re-warmup; the schedule is offset to epoch K (no other change)."""
    cfg = load_cfg()
    ck = REPLICA / "checkpoints"
    cfg["method"]["init"] = {"prototypes": str(ck / "prototypes.pt"), "correction": str(ck / "correction_final.pt")}
    src = Path(args.src) / "checkpoints" / f"generator_ep{args.from_epoch}.pt"
    assert src.exists(), src
    cfg["method"]["generator"]["resume_from"] = str(src.resolve())
    epochs = int(cfg["method"]["generator"]["epochs"])
    frac, orig = args.from_epoch / epochs, T.cosine_lambda

    def shifted(total, warmup):
        f, off = orig(total, warmup), int(round(total * frac))
        return lambda s: f(s + off) * min(1.0, (s + 1) / 200)

    T.cosine_lambda = shifted
    import random
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"research_only": True, "replica": str(REPLICA), "src": str(src),
                                               "mu_until_epoch": args.from_epoch, "mu_after": 0.0}, indent=2))
    logging.basicConfig(level=logging.INFO)
    ctx = RunContext(out, 0, logging.getLogger("signmflow_m3_curr"))
    m = Method(cfg, ctx)
    m._setup()
    splits = load_dataset(cfg)
    m.fit(splits.train, splits.val)


@torch.no_grad()
def evaluate(args):
    cfg = load_cfg()
    splits = load_dataset(cfg)
    val = splits.val
    refs = [np.asarray(val.targets[i]) for i in range(len(val))]
    out = Path(args.out)
    res, per, rng = {}, {}, np.random.default_rng(0)
    for arm, ckpt in (("replica", REPLICA / "checkpoints" / f"generator_ep{args.epoch}.pt"),
                      ("m3", out / "checkpoints" / f"generator_ep{args.epoch}.pt")):
        d = out / f"eval_ep{args.epoch}" / arm
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        for f in ("prototypes.pt", "correction_final.pt"):
            shutil.copy(REPLICA / "checkpoints" / f, d / "checkpoints" / f)
        shutil.copy(ckpt, d / "checkpoints" / "generator.pt")
        m = Method(cfg, RunContext(d, 0, logging.getLogger(arm)))
        m.load(d / "checkpoints")
        sc = score(m.predict(val.inputs), refs)
        per[arm] = sc
        res[arm] = {k: float(v.mean()) for k, v in sc.items()}
        (d / "checkpoints" / "generator.pt").unlink()      # keep disk usage low (source ckpt kept)
    res["delta_m3_minus_replica"] = {k: ci(per["m3"][k] - per["replica"][k], rng)
                                     for k in ("body", "hand", "pa_hand", "pa_body_ua")}
    (out / f"eval_ep{args.epoch}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("train", "eval", "continue"))
    p.add_argument("--out", required=True)
    p.add_argument("--mu", type=float, default=1.9)
    p.add_argument("--omega", type=float, default=4.0)
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--src", default="outputs/morae_slp/v5_probes/snmf_m3")
    p.add_argument("--from-epoch", type=int, default=100)
    args = p.parse_args()
    {"train": train, "eval": evaluate, "continue": cont}[args.cmd](args)


if __name__ == "__main__":
    main()
