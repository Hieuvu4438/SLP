"""Pair physical-loss fine-tunes with their retained V3 and retrieval references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", default="physical")
    p.add_argument("--control", default="pose")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = load_sign_smplx_split(load_yaml("configs/data/phoenix_smplx.yaml"), "val")
    index = {r["name"]: r for r in data.inputs}
    read = (("base", args.reference), ("raw_uniform", args.reference),
            (args.control, args.run / args.control), (args.candidate, args.run / args.candidate))
    metrics, outcomes, names = {}, {}, None
    for arm, source in read:
        row = json.loads((source / "scores.json").read_text())
        with np.load(source / arm / "generation.npz", allow_pickle=False) as f:
            if names is None:
                names = f.files
            if names != f.files:
                raise ValueError(f"Different IDs or ordering for {arm}")
        values = np.load(source / arm / "metrics.npy", allow_pickle=False)
        if values.shape[0] != len(names):
            raise ValueError(f"Different metric count for {arm}")
        metrics[arm] = values
        outcomes[arm] = row["arms"][arm]
    rows = [index[k] for k in names]
    a, b = args.candidate, args.control
    result = {"split": "dev", "clips": len(rows), "nfe": 5,
              "columns": list(outcomes["base"]["scores"]), "arms": outcomes,
              f"{a}_vs_{b}": paired_intervals(metrics[a] - metrics[b], rows),
              f"{a}_vs_v3": paired_intervals(metrics[a] - metrics["base"], rows),
              f"{b}_vs_v3": paired_intervals(metrics[b] - metrics["base"], rows),
              f"{a}_vs_donor": paired_intervals(metrics[a] - metrics["raw_uniform"], rows)}
    output = args.output or args.run / "comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v["scores"] for k, v in outcomes.items()}, flush=True)


if __name__ == "__main__":
    main()
