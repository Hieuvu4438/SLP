"""Dev-only mean-pose and nearest-train controls at fixed generated durations."""

import argparse
import json
from pathlib import Path

import numpy as np

from methods.articulator_spectral_flow.method import BENCHMARK_DATASETS
from scripts.run import run_one
from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split

from .compare_dev import index_unique, read_archive

METRICS = [
    "soke_dtw_jpe_body", "soke_dtw_jpe_hand", "soke_dtw_pa_jpe_body",
    "soke_dtw_pa_jpe_hand", "soke_dtw_pa_jpe_body_ua",
]


def save_predictions(ctx, method, split, predictions, metrics):
    names = index_unique([row["name"] for row in split.inputs])
    result = {key: predictions[index] for key, index in names.items()}
    temp = ctx.run_dir / "predictions.npz.tmp"
    with temp.open("wb") as f:
        np.savez_compressed(f, **result)
    temp.replace(ctx.run_dir / "predictions.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=BENCHMARK_DATASETS, required=True)
    parser.add_argument("--anchor", type=Path, required=True, help="complete dev generated archive")
    parser.add_argument("--out", type=Path, required=True, help="output directory for duration control manifest")
    parser.add_argument("--name-prefix", default="asf_length_controls")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    opts = compose("text_retrieval", args.data, [])
    dev = load_sign_smplx_split(opts, "val")
    keys = index_unique([row["name"] for row in dev.inputs])
    archive = read_archive(args.anchor, keys.keys(), allow_subset=False)
    args.out.mkdir(parents=True, exist_ok=True)
    lengths = {key: len(archive[key]) for key in keys}
    length_path = (args.out / "lengths.json").resolve()
    length_path.write_text(json.dumps(lengths, indent=2) + "\n")
    record = {
        "data": args.data, "split": "val", "source": str(args.anchor.resolve()), "cohort_n": len(keys),
        "seed": args.seed, "metric_names": METRICS,
    }
    (args.out / "control_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    opts["eval"]["metrics"] = METRICS
    opts["method"]["lengths_file"] = str(length_path)
    for mode in ("mean_pose", "retrieval"):
        opts["method"]["mode"] = mode
        run_one(opts, args.seed, f"{args.name_prefix}_{mode}", "val", on_evaluated=save_predictions)


if __name__ == "__main__":
    main()
