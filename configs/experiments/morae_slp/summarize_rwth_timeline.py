"""Pair full-sequence timeline variants with the unchanged V3 and the direct fine-tune."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    root = args.directory
    split = torch.load(root / "val.pt", weights_only=True, map_location="cpu")
    rows, aligned = split["rows"], (split["dense"] >= 0).all(-1).numpy()
    del split
    ids = [r["name"] for r in rows]
    variants, errors = {}, {}
    columns = None
    matched = None
    for subdir in ("direct", "conditional", "conditional_exact", "reliability"):
        base = root / subdir
        if not (base / "summary.json").exists():
            continue
        data = json.loads((base / "summary.json").read_text())
        header = {key: data[key] for key in ("split", "n", "updates", "batch", "temperature", "nfe")}
        matched = header if matched is None else matched
        if matched != header:
            raise ValueError(f"Fine-tune or inference budget differs for {subdir}")
        for arm, row in data["arms"].items():
            columns = row["columns"] if columns is None else columns
            if columns != row["columns"]:
                raise ValueError("Metric columns differ between runs")
            run = base / arm
            with np.load(run / "generation.npz", allow_pickle=False) as f:
                if f.files != ids:
                    raise ValueError(f"Different clip ordering in {subdir}/{arm}")
            values = np.load(run / "geometry.npy", allow_pickle=False)
            if values.shape != (len(ids), len(columns)):
                raise ValueError(f"Unexpected shape for {subdir}/{arm} metrics")
            variants[arm], errors[arm] = row, values
    comparisons = {}
    requested = (
        ("posterior_mean", "direct"), ("coherent_0", "posterior_mean"),
        ("coherent_1", "posterior_mean"), ("external", "direct"), ("greedy", "direct"),
        ("posterior_mean", "permuted_mean"), ("reliable_mean", "shifted_reliability"),
        ("amplified_reliable", "amplified_shifted"), ("amplified_reliable", "direct"),
    )
    for arm in variants:
        if arm != "v3":
            comparisons[f"{arm}_vs_v3"] = paired_intervals(errors[arm] - errors["v3"], rows)
    for a, b in requested:
        if a in errors and b in errors:
            comparisons[f"{a}_vs_{b}"] = paired_intervals(errors[a] - errors[b], rows)
    if "oracle" in errors and "null" in errors:
        i = aligned.nonzero()[0]
        comparisons["oracle_vs_null_aligned"] = paired_intervals(
            errors["oracle"][i] - errors["null"][i], [rows[j] for j in i]
        )
    bt_path = root / "backtranslation.json"
    bt = json.loads(bt_path.read_text()) if bt_path.exists() else {}
    result = {"setup": matched, "columns": columns, "arms": variants, "geometry_pairs": comparisons,
              "backtranslation": bt}
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Scored", list(variants), flush=True)


if __name__ == "__main__":
    main()
