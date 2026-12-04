"""Replay the same completion, replacing only wrists or only fingers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.probe_wrist_hand_factorial import FINGERS, WRIST
from slp.data.sign_smplx import load_sign_smplx_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--completion", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    val = load_sign_smplx_split(cfg, "val")
    indices = {r["name"]: i for i, r in enumerate(val.inputs)}
    with (np.load(args.baseline, allow_pickle=False) as a,
          np.load(args.completion, allow_pickle=False) as b):
        names = a.files
        if set(names) != set(b.files):
            raise ValueError("Baseline and completion must have identical validation IDs")
        originals, new = [a[n] for n in names], [b[n] for n in names]
    target = [val.targets[indices[n]] for n in names]
    inputs = [val.inputs[indices[n]] for n in names]
    for orig, repair in zip(originals, new, strict=True):
        if (orig.shape != repair.shape or not np.array_equal(orig[:, :24], repair[:, :24])
                or not np.array_equal(orig[:, 120:], repair[:, 120:])):
            raise ValueError("Completion changed the length or proximal motion")
    base, speed = evaluate(originals, target)
    result = {"split": "val", "clips": len(names), "baseline": str(args.baseline),
              "completion": str(args.completion), "metric_order": list(base),
              "results": {"unchanged": {**{k: float(v.mean()) for k, v in base.items()},
                                        **speed}}}
    for tag, selection in (("wrist_only", WRIST), ("finger_only", FINGERS)):
        poses = []
        for a, b in zip(originals, new, strict=True):
            pose = a.copy()
            pose[:, selection] = b[:, selection]
            poses.append(pose)
        score, dynamic = evaluate(poses, target)
        destination = args.output / tag
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / "generation.npz", **dict(zip(names, poses, strict=True)))
        stats = {k: float(v.mean()) for k, v in score.items()} | dynamic
        delta = np.stack([score[k] - base[k] for k in base], axis=1)
        result["results"][tag] = stats | {"paired_delta": paired_intervals(delta, inputs)}
        print(tag, stats, flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
