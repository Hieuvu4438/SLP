"""Export PHOENIX val motions for the shared SOKE and independent MaDiS scorers."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from methods.motion_alignment.method import Method
from slp.data.sign_smplx import load_sign_smplx_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--planner", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--strength", type=float, default=0.7)
    p.add_argument("--radius", type=int, default=10)
    args = p.parse_args()
    torch.set_num_threads(3)
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    m = Method(cfg, SimpleNamespace(seed=cfg["seed"]))
    m.load(args.run / "checkpoints")
    if args.steps is not None:
        m.hparams["sample"]["steps"] = args.steps
    if args.planner:
        m.attach_planner(args.planner, strength=args.strength, radius=args.radius)
    ds = load_sign_smplx_split(cfg, "val")
    ids = [i["name"] for i in ds.inputs]
    assert len(set(ids)) == len(ds.inputs)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, **dict(zip(ids, m.predict(ds.inputs), strict=True)))


if __name__ == "__main__":
    main()
