"""CLI workflow runner for Motion Alignment (caching, FK audit, union training, probes).

Usage:
    python -m methods.motion_alignment presets
    python -m methods.motion_alignment audit-fk
    python -m methods.motion_alignment cache-teachers --out outputs/motion_alignment/teacher_cache
    python -m methods.motion_alignment train --preset A4 --budget pilot --seed 0 --union
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

from slp import config as config_lib
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import SMPLXJoints
from slp.tracking.run import create_run
from slp.utils.seed import set_seed

from .a4_latent_flow import PRESET_DESCRIPTIONS, apply_experiment_preset
from .core.data import MotionClipDataset, load_union_splits
from .core.geometry import DifferentiableSMPLXFK
from .core.teachers import (
    MaDiSTeacher,
    MotionBERTTeacher,
    ShardedTeacherCache,
    TeacherBundle,
    UniSignTeacher,
)
from .core.teachers.thmr import THMRTeacher
from .method import Method


def _cmd_presets(_args: argparse.Namespace) -> None:
    for name, desc in PRESET_DESCRIPTIONS.items():
        print(f"{name:16s}  {desc}")


def _cmd_audit_fk(args: argparse.Namespace) -> None:
    eval_fk = SMPLXJoints("cpu")
    diff_fk = DifferentiableSMPLXFK()
    max_err = 0.0
    for name in args.datasets:
        cfg = yaml.safe_load((Path("configs/data") / f"{name}.yaml").read_text())
        sp = load_sign_smplx_split(cfg, "train")
        clip = sp.targets[0][: args.frames]
        ej, el, er = eval_fk(clip, chunk=16, normalised=True)
        dj, dl, dr = diff_fk(torch.from_numpy(clip), chunk=16, normalised=True)
        err_j = float((ej - dj).abs().max().item())
        err_l = float((el - dl).abs().max().item())
        err_r = float((er - dr).abs().max().item())
        cur = max(err_j, err_l, err_r)
        max_err = max(max_err, cur)
        print(f"{name:22s} max_err={cur:.2e} m (joints={err_j:.2e}, lhand={err_l:.2e}, rhand={err_r:.2e})")
    if max_err >= 1e-5:
        sys.exit(f"FK parity check FAILED: {max_err:.2e} >= 1e-5 m")
    print(f"OK: FK parity < 1e-5 m across all datasets (max={max_err:.2e} m)")


def _cmd_cache_teachers(args: argparse.Namespace) -> None:
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    splits = load_union_splits(args.datasets, args.split)
    ds = MotionClipDataset(splits, limit_per_split=args.limit)

    fk = DifferentiableSMPLXFK().to(device)
    is_rand = args.control == "random"
    for key in ("body_target", "hand_target", "coordination_target"):
        if getattr(args, key) == "none":
            setattr(args, key, None)
    targets = (args.body_target, args.hand_target, args.coordination_target)
    madis = None
    if "madis" in targets or args.control == "swapped":
        madis = MaDiSTeacher(
            None if is_rand else args.madis_file,
            tap=args.madis_tap,
            random_init=is_rand,
            random_seed=args.control_seed,
            verify_sha256=args.verify_sha256,
        ).to(device)
    unisign = None
    if "unisign" in targets or args.control == "swapped":
        unisign = UniSignTeacher(
            None if is_rand else args.unisign_file,
            pool=args.unisign_pool,
            random_init=is_rand,
            random_seed=args.control_seed + 1,
            verify_sha256=args.verify_sha256,
        ).to(device)
    motionbert = None
    if args.body_target == "motionbert":
        motionbert = MotionBERTTeacher(
            None if is_rand else args.motionbert_file,
            pool=args.unisign_pool,
            random_init=is_rand,
            random_seed=args.control_seed + 2,
            verify_sha256=args.verify_sha256,
        ).to(device)

    thmr = None
    if args.coordination_target == "thmr":
        thmr = THMRTeacher(args.thmr_dir, random_init=is_rand, random_seed=args.control_seed)
    bundle = TeacherBundle(
        thmr=thmr,
        madis=madis,
        unisign=unisign,
        motionbert=motionbert,
        fk=fk,
        body_target=args.body_target,
        hand_target=args.hand_target,
        coordination_target=args.coordination_target,
        control=args.control,
    ).to(device)

    def entries():
        for idx in range(len(ds)):
            item = ds[idx]
            feats, valid = bundle.extract_clip(item["pose"].to(device))
            yield item["key"], {k: v.cpu() for k, v in feats.items()}, valid
            if (idx + 1) % 500 == 0 or idx + 1 == len(ds):
                print(f"Extracted {idx + 1}/{len(ds)} clips", flush=True)

    cache = ShardedTeacherCache(args.out, shard_size=args.shard_size)
    stats = cache.write_all(
        entries(),
        std_floor=1e-4,
        metadata={
            "datasets": list(args.datasets),
            "split": args.split,
            "control": args.control,
            "madis_tap": args.madis_tap,
            "unisign_pool": args.unisign_pool,
            "control_seed": args.control_seed,
            "body_target": args.body_target,
            "hand_target": args.hand_target,
            "coordination_target": args.coordination_target,
        },
    )
    print(f"Saved sharded cache to {args.out}: {len(cache)} clips, active channels:")
    for g, mask in stats.active_mask.items():
        print(f"  {g:8s}: {int(mask.sum())}/{int(mask.numel())} active")


def _cmd_train(args: argparse.Namespace) -> None:
    base_cfg = config_lib.compose("motion_alignment", args.data)
    cfg = apply_experiment_preset(base_cfg, args.preset, budget=args.budget)
    cfg = config_lib.deep_merge(cfg, config_lib.parse_overrides(args.overrides))
    if args.union:
        cfg["method"]["union"]["enabled"] = True
    if args.teacher_cache is not None:
        cfg["method"]["teacher_cache_dir"] = args.teacher_cache
    if args.device is not None:
        cfg["method"]["device"] = args.device

    set_seed(args.seed, True)
    ctx = create_run(cfg, args.seed, args.name, "val")
    train_sp = load_sign_smplx_split(cfg, "train")
    val_sp = load_sign_smplx_split(cfg, "val")
    method = Method(cfg, ctx)
    method.fit(train_sp, val_sp)
    method.save()
    summary = {
        "preset": args.preset,
        "budget": args.budget,
        "seed": args.seed,
        "run_dir": str(ctx.run_dir),
        "ckpt": str(ctx.ckpt_dir / "model.pt"),
    }
    print(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m methods.motion_alignment")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("presets", help="List experiment presets")

    p_fk = sub.add_parser("audit-fk", help="Verify differentiable SMPL-X FK parity < 1e-5 m")
    p_fk.add_argument(
        "--datasets",
        nargs="+",
        default=["phoenix_smplx", "csl_smplx", "how2sign_smplx_soke"],
    )
    p_fk.add_argument("--frames", type=int, default=32)

    p_ct = sub.add_parser("cache-teachers", help="Extract sharded FP16 teacher features + FP64 stats")
    p_ct.add_argument("--out", required=True)
    p_ct.add_argument(
        "--datasets",
        nargs="+",
        default=["phoenix_smplx", "csl_smplx", "how2sign_smplx_soke"],
    )
    p_ct.add_argument("--split", default="train", choices=["train", "val"])
    p_ct.add_argument("--limit", type=int, default=None)
    p_ct.add_argument("--shard-size", type=int, default=512)
    p_ct.add_argument("--device", default="auto")
    p_ct.add_argument("--madis-file", default="third_party/MaDiS/hf_assets/tokenizer.ckpt")
    p_ct.add_argument("--madis-tap", default="s2", choices=["s2", "s4"])
    p_ct.add_argument("--unisign-file", default="third_party/unisign_ckpt/csl_stage1_weight.pth")
    p_ct.add_argument("--unisign-pool", type=int, default=2)
    p_ct.add_argument("--motionbert-file", default=None)
    p_ct.add_argument("--thmr-dir", default="data/pretrained/thmr")
    p_ct.add_argument("--body-target", default="madis", choices=["none", "madis", "unisign", "motionbert"])
    p_ct.add_argument("--hand-target", default="madis", choices=["none", "madis", "unisign"])
    p_ct.add_argument("--coordination-target", default="unisign", choices=["none", "madis", "unisign", "thmr"])
    p_ct.add_argument("--control", default="none", choices=["none", "random", "swapped", "circular_shift"])
    p_ct.add_argument("--control-seed", type=int, default=17)
    p_ct.add_argument("--verify-sha256", action="store_true")

    p_tr = sub.add_parser("train", help="Train a preset configuration (union or single corpus)")
    p_tr.add_argument("--preset", default="A4", choices=list(PRESET_DESCRIPTIONS.keys()))
    p_tr.add_argument("--budget", default="pilot", choices=["full", "pilot", "smoke"])
    p_tr.add_argument("--data", default="phoenix_smplx")
    p_tr.add_argument("--union", action="store_true")
    p_tr.add_argument("--name", default="motion_alignment_run")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--teacher-cache", default=None)
    p_tr.add_argument("--device", default=None)
    p_tr.add_argument("overrides", nargs="*")

    args = ap.parse_args(argv)
    if args.cmd == "presets":
        _cmd_presets(args)
    elif args.cmd == "audit-fk":
        _cmd_audit_fk(args)
    elif args.cmd == "cache-teachers":
        _cmd_cache_teachers(args)
    elif args.cmd == "train":
        _cmd_train(args)


if __name__ == "__main__":
    main()
