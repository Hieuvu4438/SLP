"""Score wrist orientation and local fingers on one fixed arm-based alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.probe_wrist_hand_factorial import (
    FINGERS,
    global_wrist,
    matched_reference,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats


def orientation_error(a: Rotation, b: Rotation) -> float:
    return float(np.degrees((a.inv() * b).magnitude()).mean())


def geometry(pred, ref, mean, std) -> list[float]:
    x, y = [p * std + mean for p in (pred, ref)]
    wrists = [orientation_error(global_wrist(x, k)[1], global_wrist(y, k)[1])
              for k in range(2)]
    fingers = orientation_error(*[Rotation.from_rotvec(a[:, FINGERS].reshape(-1, 3))
                                  for a in (x, y)])
    return [*wrists, fingers]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variants", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    val = load_sign_smplx_split(cfg, "val")
    row = {d["name"]: i for i, d in enumerate(val.inputs)}
    mean, std = soke_stats()
    with np.load(args.baseline, allow_pickle=False) as db:
        names = db.files
        base = [db[name] for name in names]
    ref = [matched_reference(p, val.targets[row[n]]) for n, p in zip(names, base, strict=True)]
    labels = [val.inputs[row[n]] for n in names]
    first = np.array([geometry(p, q, mean, std) for p, q in zip(base, ref, strict=True)])
    result = {"split": "val", "clips": len(names), "metrics_degrees":
              ["left_global_wrist", "right_global_wrist", "finger_local_rotation"],
              "baseline": paired_intervals(first, labels), "variants": {}}
    for path in args.variants:
        with np.load(path, allow_pickle=False) as db:
            if set(db.files) != set(names):
                raise ValueError(f"Validation ID mismatch: {path}")
            poses = [db[name] for name in names]
        if any(x.shape != y.shape or not np.allclose(x[:, :24], y[:, :24])
               for x, y in zip(poses, base, strict=True)):
            raise ValueError(f"Proximal motion or length differs from the baseline: {path}")
        value = np.array([geometry(p, q, mean, std) for p, q in zip(poses, ref, strict=True)])
        result["variants"][path.parent.name] = {"means": paired_intervals(value, labels),
                                               "delta": paired_intervals(value - first, labels)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
