"""Combine a frozen flow and its trained planner into one teacher-free checkpoint."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from methods.motion_alignment.method import Method
from slp.data.sign_smplx import load_sign_smplx_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=0.7)
    parser.add_argument("--radius", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Positive number of solver steps required")
    torch.set_num_threads(3)
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    ctx = SimpleNamespace(seed=cfg["seed"], ckpt_dir=args.out / "checkpoints")
    if (ctx.ckpt_dir / "model.pt").exists():
        parser.error("Choose a new output directory to preserve the existing model")
    method = Method(cfg, ctx)
    method.load(args.run / "checkpoints")
    method.attach_planner(args.planner, strength=args.strength, radius=args.radius)
    method.hparams["sample"]["steps"] = args.steps
    batch = load_sign_smplx_split(cfg, "val").inputs[:3]
    predictions = method.predict(batch)
    method.save()
    cfg["method"] = method.hparams
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    del method
    restored = Method(cfg, ctx)
    restored.load(ctx.ckpt_dir)
    for a, b in zip(predictions, restored.predict(batch), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    print("Verified", ctx.ckpt_dir / "model.pt")


if __name__ == "__main__":
    main()
