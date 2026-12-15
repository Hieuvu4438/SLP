"""Resumable 3-stage MoRAE V3 + Multi-Mask (J-C_h-W) training and DEV evaluation CLI.

Stages (matching SignRAE / MoRAE V3; only Stage 1 Sign-JEPA masking changes):
  1. ``jepa``  MultiMaskSignJEPA (8x768, 6x384, EMA 0.996->1, 60k updates) with time-varying
               ``J-C_h-W`` masking + strict velocity dependency closure on the pretrain split(s).
  2. ``ae``    Compact latent AE (d=64, 3072 attn + 4x512 decoder, 30k updates) on frozen teacher
               features + calibration -> ``ae.pt``.
  3. ``flow``  MoRAE V3 DiT-M latent flow + mBART fine-tuning on the target dataset(s),
               evaluated on DEV (never test) via the shared SOKE evaluator.

Example:
    python -u -m methods.morae_slp.multimask.train \
        --policy J-C_h-W \
        --pretrain-datasets phoenix_smplx,csl_smplx,how2sign_smplx_soke \
        --target-datasets phoenix_smplx \
        --out outputs/morae_slp/multimask/v3_jcw_seed0 \
        --seed 0
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import Tensor

from slp import config as config_lib
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.tracking.run import RunContext
from slp.utils.git import git_diff, git_info
from slp.utils.logging import get_logger
from slp.utils.seed import set_seed

from ..core.autoencoder import LatentSpace
from ..core.data import Batch, ConcatSplit, PoseDataset
from ..core.jepa import teacher_momentum
from ..core.stages import (JEPA_VERSION, atomic_save, calibrate, jepa_arch, load_jepa,
                           resolve, save_jepa, save_space, space_spec, train_autoencoder)
from ..core.training import (evaluate_loader, lr_factor, make_loader, make_optimizer,
                             precision_context)
from ..v3.method import Method
from .jepa import MultiMaskSignJEPA
from .policies import MultiMaskPolicy

# MoRAE V3 Table 3 / V3 recipe defaults per target dataset: (flow_updates, temperature).
V3_TARGET_RECIPES: dict[str, tuple[int, float]] = {
    "phoenix_smplx": (30_000, 1.0),
    "csl_smplx": (40_000, 0.7),
    "how2sign_smplx_soke": (40_000, 1.0),
}

# Shared V3 Flow overrides (matches configs/experiments/morae_slp/sign_jepa_ablation.py Table 3 V3).
V3_FLOW_OVERRIDES: tuple[str, ...] = (
    "method.text.finetune=true",
    "method.text.lr_scale=0.1",
    "method.flow.token_drop=0.1",
    "method.flow.select=flow",
    "method.flow.batch_size=64",
    "method.flow.microbatch=16",
    "method.latent.recalibrate=true",
    "method.sampler.solver=euler",
    "method.sampler.steps=5",
    "method.sampler.cfg_scale=1.0",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="J-C_h-W", help="Multimask policy name (default: J-C_h-W)")
    p.add_argument("--stage", choices=("jepa", "ae", "flow", "all"), default="all")
    p.add_argument("--pretrain-datasets", default="phoenix_smplx,csl_smplx,how2sign_smplx_soke",
                   help="Comma-separated dataset names for Stage 1 JEPA and Stage 2 AE")
    p.add_argument("--target-datasets", default="phoenix_smplx",
                   help="Comma-separated dataset names for Stage 3 MoRAE V3 Flow + DEV eval")
    p.add_argument("--out", required=True, help="Output directory (reused to resume stages)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=float, default=25.0, help="Nominal FPS for temporal mask spans")
    p.add_argument("--resume-every", type=int, default=2000,
                   help="Save resumable Stage 1 JEPA optimizer checkpoint every N updates")
    p.add_argument("overrides", nargs="*", help="Extra config overrides key.sub=value")
    return p.parse_args(argv)


def load_union(names: list[str], overrides: list[str]):
    trains, vals, stats = [], [], set()
    cfg = None
    for name in names:
        cfg = config_lib.compose("morae_slp", name, overrides)
        stats.add(cfg["data"]["stats"])
        trains.append(load_sign_smplx_split(cfg, "train"))
        vals.append(load_sign_smplx_split(cfg, "val"))
    if len(stats) != 1:
        raise ValueError(f"All pretrain datasets must share one pose normalisation, got {sorted(stats)}")
    return cfg, ConcatSplit(trains), ConcatSplit(vals), stats.pop()


def train_multimask_jepa(train, val, hp: dict, policy: MultiMaskPolicy, device: torch.device,
                         precision: str, ctx: RunContext, out_path: Path,
                         *, resume_path: Path | None = None, resume_every: int = 2000,
                         train_limit: int | None = None, val_limit: int | None = None
                         ) -> tuple[MultiMaskSignJEPA, dict]:
    """Resumable Stage 1 MultiMaskSignJEPA training loop (exact MoRAE V3 schedule)."""
    cfg = hp["jepa"]
    arch = jepa_arch(cfg)
    model = MultiMaskSignJEPA(**arch).to(device)
    params = [*model.online.parameters(), *model.predictor.parameters(), model.mask_value]
    optimizer = make_optimizer(params, cfg)

    start_step = 0
    elapsed_prior = 0.0
    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        if ckpt.get("policy_sha256") != policy.sha256 or ckpt.get("arch") != arch:
            raise ValueError(f"{resume_path}: policy or architecture changed; refusing resume")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        elapsed_prior = float(ckpt.get("elapsed_seconds", 0.0))
        ctx.logger.info("Resuming MultiMaskSignJEPA (%s) from step %d/%d",
                        policy.name, start_step, cfg["updates"])

    crop = (cfg["crop_min"], cfg["crop_max"])
    loader = make_loader(PoseDataset(train, train_limit, crop), cfg, hp["workers"], device,
                         ctx.seed + start_step, shuffle=True)
    val_loader = make_loader(PoseDataset(val, val_limit), cfg, hp["workers"], device, ctx.seed,
                             shuffle=False)

    total = int(cfg["updates"])
    eval_every = int(cfg["eval_every"])
    base_lr = float(cfg["lr"])
    grad_clip = float(cfg["grad_clip"])

    def save_final() -> None:
        save_jepa(model, arch, out_path, extra={
            "multimask": {"policy": policy.name, "weights": policy.weights,
                          "policy_sha256": policy.sha256, "fps": policy.fps,
                          "manual_only": policy.manual_only, "velocity_closure": True},
        })

    def save_resume(step: int, elapsed: float) -> None:
        if resume_path is None:
            return
        atomic_save({
            "version": JEPA_VERSION, "arch": arch, "policy_sha256": policy.sha256,
            "policy": policy.name, "step": step, "elapsed_seconds": elapsed,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        }, resume_path)

    def validate() -> dict[str, float]:
        val_draw = {"n": 0}

        def val_criterion(batch: Batch) -> dict[str, Tensor]:
            mask, _ = policy.sample_batch(batch.lengths, seed=ctx.seed + 10007,
                                          draw_index=val_draw["n"], max_len=batch.values.shape[1])
            val_draw["n"] += 1
            return model.loss(batch.values, batch.lengths, mask.to(device))

        return evaluate_loader(val_loader, val_criterion, device, precision)

    ctx.logger.info("MultiMaskSignJEPA [%s]: %d clips, %d updates (from %d), weights=%s",
                    policy.name, len(loader.dataset), total, start_step,
                    {k: round(v, 2) for k, v in policy.weights.items()})

    if start_step >= total:
        save_final()
        return model.eval(), arch

    model.train()
    iterator = iter(loader)
    started = time.monotonic()
    running: dict[str, list[float]] = {}
    draw_counter = start_step * max(1, int(cfg["batch_size"]) // max(1, int(cfg["microbatch"])))

    for step in range(start_step + 1, total + 1):
        lr = base_lr * lr_factor(step, total, cfg["warmup_updates"], cfg["min_lr_ratio"])
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        optimizer.zero_grad(set_to_none=True)
        try:
            micros = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            micros = next(iterator)

        total_items = sum(len(mb.lengths) for mb in micros)
        step_logs: dict[str, float] = {}
        for mb in micros:
            mb = mb.to(device)
            weight = len(mb.lengths) / total_items
            mask, mstats = policy.sample_batch(mb.lengths, seed=ctx.seed, draw_index=draw_counter,
                                               max_len=mb.values.shape[1])
            draw_counter += 1
            with precision_context(device, precision):
                out = model.loss(mb.values, mb.lengths, mask.to(device))
                (out["loss"] * weight).backward()
            for k, v in out.items():
                step_logs[k] = step_logs.get(k, 0.0) + float(v.detach()) * weight
            for k, v in mstats.items():
                step_logs[k] = step_logs.get(k, 0.0) + float(v) * weight

        grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"MultiMaskSignJEPA: non-finite gradient norm at step {step}")
        optimizer.step()
        model.update_teacher(teacher_momentum(step, total, cfg["momentum"]))
        step_logs["grad_norm"] = float(grad_norm)
        for k, v in step_logs.items():
            running.setdefault(k, []).append(v)

        if step == 1 or step % eval_every == 0 or step == total:
            elapsed = elapsed_prior + (time.monotonic() - started)
            metrics = {f"jepa/train_{k}": sum(v) / len(v) for k, v in running.items()}
            metrics["jepa/lr"] = lr
            metrics["jepa/elapsed_s"] = elapsed
            running.clear()
            if step % eval_every == 0 or step == total:
                val_metrics = validate()
                metrics.update({f"jepa/val_{k}": v for k, v in val_metrics.items()})
                model.train()
            ctx.log_metrics(metrics, step=step)
            if step % resume_every == 0 or step == total:
                save_resume(step, elapsed)

    save_final()
    if resume_path is not None and resume_path.is_file():
        resume_path.unlink(missing_ok=True)
    return model.eval(), arch


def run_ae_stage(jepa_path: Path, ae_path: Path, train, val, hp: dict, stats: str,
                 device: torch.device, precision: str, ctx: RunContext,
                 pretrain_names: list[str], policy: MultiMaskPolicy,
                 train_limit: int | None, val_limit: int | None) -> None:
    if ae_path.is_file():
        ctx.logger.info("Reusing completed Stage 2 AE: %s", ae_path)
        return
    jepa, arch = load_jepa(jepa_path, device)
    spec = space_spec(hp, arch)
    torch.manual_seed(ctx.seed)
    space = LatentSpace(**spec).to(device)
    space.load_teacher(jepa)
    del jepa
    train_autoencoder(space, spec, train, val, hp, device, precision, ctx, ae_path,
                      train_limit, val_limit, stats)
    space.eval().requires_grad_(False)
    info = calibrate(space, train, hp, device, train_limit)
    save_space(space, spec, ae_path, extra={
        "calibration": info, "data": pretrain_names, "init_jepa": str(jepa_path),
        "multimask": {"policy": policy.name, "policy_sha256": policy.sha256},
    })
    ctx.logger.info("Saved calibrated Stage 2 AE %s (%s)", ae_path, info)


def run_flow_stage(target: str, ae_path: Path, flow_dir: Path, seed: int,
                   extra_overrides: list[str], policy: MultiMaskPolicy,
                   logger) -> dict[str, float]:
    metrics_path = flow_dir / "metrics.json"
    if metrics_path.is_file():
        logger.info("Reusing completed Stage 3 flow (%s): %s", target, metrics_path)
        return json.loads(metrics_path.read_text())
    updates, temperature = V3_TARGET_RECIPES.get(target, (30_000, 1.0))
    overrides = [
        *V3_FLOW_OVERRIDES,
        f"method.init_ae={ae_path}",
        f"method.flow.updates={updates}",
        f"method.sampler.temperature={temperature}",
        *extra_overrides,
    ]
    cfg = config_lib.compose("morae_slp", target, overrides)
    cfg = {**cfg, "method_name": "morae_slp", "seed": seed,
           "experiment": f"morae_v3_multimask_{policy.name}_{target}", "eval_split": "val"}
    flow_dir.mkdir(parents=True, exist_ok=True)
    config_lib.dump(cfg, flow_dir / "config.yaml")
    flow_logger = get_logger(f"morae_multimask.flow.{target}", flow_dir / "log.txt")
    ctx = RunContext(flow_dir, seed, flow_logger)
    set_seed(seed, True)
    train_split = load_sign_smplx_split(cfg, "train")
    val_split = load_sign_smplx_split(cfg, "val")
    t0 = time.monotonic()
    model = Method(cfg, ctx)
    model.fit(train_split, val_split)
    model.save()
    preds = model.predict(val_split.inputs)
    if cfg["method"].get("export_predictions", True):
        import numpy as np
        np.savez_compressed(
            flow_dir / "predictions.npz",
            **{str(item.get("name", i)): np.asarray(p, dtype=np.float32)
               for i, (item, p) in enumerate(zip(val_split.inputs, preds, strict=True))},
        )
    scores = evaluate(preds, val_split.targets, cfg["eval"]["metrics"])
    elapsed = time.monotonic() - t0
    scores_out = {**scores, "wall_seconds": elapsed, "policy": policy.name,
                  "policy_sha256": policy.sha256, "target": target, "split": "val"}
    metrics_path.write_text(json.dumps(scores_out, indent=2))
    flow_logger.info("Flow (%s) DEV metrics in %.1fs: %s", target, elapsed,
                     {k: round(v, 4) for k, v in scores.items()})
    return scores_out


def main(argv=None) -> dict:
    args = parse_args(argv)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed, True)
    policy = MultiMaskPolicy(args.policy, fps=args.fps)

    pretrain_names = [n.strip() for n in args.pretrain_datasets.split(",") if n.strip()]
    target_names = [n.strip() for n in args.target_datasets.split(",") if n.strip()]

    logger = get_logger(f"morae_multimask.{out.name}", out / "log.txt")
    git = git_info()
    meta_path = out / "meta.json"
    if not meta_path.is_file():
        meta_path.write_text(json.dumps({
            "policy": policy.name, "weights": policy.weights, "policy_sha256": policy.sha256,
            "fps": policy.fps, "pretrain_datasets": pretrain_names,
            "target_datasets": target_names, "seed": args.seed,
            "overrides": list(args.overrides), "git": git, "command": " ".join(sys.argv),
            "host": socket.gethostname(), "started_at": datetime.now().isoformat(timespec="seconds"),
        }, indent=2))
        if git["dirty"]:
            (out / "code.diff").write_text(git_diff())

    jepa_dir = out / "jepa"
    ae_dir = out / "ae"
    jepa_path = jepa_dir / "jepa.pt"
    ae_path = ae_dir / "ae.pt"
    results: dict = {"policy": policy.name, "out": str(out), "stages": {}}

    if args.stage in ("jepa", "ae", "all"):
        cfg, train, val, stats = load_union(pretrain_names, list(args.overrides))
        hp = cfg["method"]
        requested = hp["device"]
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                              if requested == "auto" else requested)
        precision = hp["precision"]
        train_limit = hp["debug_limit"]
        val_limit = hp["val_limit"] * len(pretrain_names) if hp["val_limit"] is not None else None
        if train_limit is not None:
            val_limit = min(train_limit, val_limit) if val_limit is not None else train_limit

        if args.stage in ("jepa", "all"):
            if jepa_path.is_file():
                logger.info("Reusing completed Stage 1 JEPA: %s", jepa_path)
            else:
                jepa_dir.mkdir(parents=True, exist_ok=True)
                jctx = RunContext(jepa_dir, args.seed,
                                  get_logger(f"morae_multimask.jepa.{out.name}", jepa_dir / "log.txt"))
                t0 = time.monotonic()
                train_multimask_jepa(
                    train, val, hp, policy, device, precision, jctx, jepa_path,
                    resume_path=jepa_dir / "jepa_resume.pt", resume_every=args.resume_every,
                    train_limit=train_limit, val_limit=val_limit,
                )
                results["stages"]["jepa_seconds"] = time.monotonic() - t0
            results["jepa"] = str(jepa_path)

        if args.stage in ("ae", "all"):
            if not jepa_path.is_file():
                raise FileNotFoundError(f"Stage 2 AE requires Stage 1 checkpoint {jepa_path}")
            ae_dir.mkdir(parents=True, exist_ok=True)
            actx = RunContext(ae_dir, args.seed,
                              get_logger(f"morae_multimask.ae.{out.name}", ae_dir / "log.txt"))
            t0 = time.monotonic()
            run_ae_stage(jepa_path, ae_path, train, val, hp, stats, device, precision, actx,
                         pretrain_names, policy, train_limit, val_limit)
            results["stages"]["ae_seconds"] = time.monotonic() - t0
            results["ae"] = str(ae_path)

    if args.stage in ("flow", "all"):
        if not ae_path.is_file():
            raise FileNotFoundError(f"Stage 3 Flow requires calibrated AE {ae_path}")
        results["flow"] = {}
        for target in target_names:
            flow_dir = out / "flow" / target
            scores = run_flow_stage(target, ae_path, flow_dir, args.seed,
                                    list(args.overrides), policy, logger)
            results["flow"][target] = scores

    (out / "summary.json").write_text(json.dumps(results, indent=2))
    logger.info("Finished stage=%s for policy=%s -> %s", args.stage, policy.name, out / "summary.json")
    return results


if __name__ == "__main__":
    main()
