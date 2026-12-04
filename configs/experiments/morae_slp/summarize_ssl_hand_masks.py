"""Pool paired PHOENIX effects across completed SSL mask pilots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.diagnose_generation import group
from slp.evaluation.metrics import cluster_bootstrap_ci

CONTRASTS = (
    ("block_pose", "clean_pose"), ("joint_pose", "clean_pose"),
    ("block_jepa", "block_pose"), ("joint_jepa", "joint_pose"),
    ("block_jepa", "joint_jepa"), ("block_pose", "joint_pose"),
    ("block_jepa", "clean_pose"), ("joint_jepa", "clean_pose"),
)
ERRORS = ("hand_jpe", "hand_pa", "body_jpe", "hand_jpe_cm_per_step",
          "hand_pa_cm_per_step", "aligned_wrist_deg")


def summarize_clip_effects(effects, groups):
    seeds = {str(seed): float(values.mean()) for seed, values in effects.items()}
    pooled = np.stack(list(effects.values())).mean(axis=0)
    mean, low, high, _ = cluster_bootstrap_ci(pooled, groups)
    return {
        "mean": mean,
        "clip_ci95": [low, high],
        "seed_means": seeds,
        "seed_sd": float(np.std(list(seeds.values()), ddof=1)) if len(seeds) > 1 else None,
    }


def load(directory):
    plan = json.loads((directory / "plan.json").read_text())
    swaps = json.loads((directory / "caption_swaps.json").read_text())
    scores = {}
    for arm in plan["arms"]:
        path = directory / f"{arm}_scores.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed metrics for {arm} in {directory}")
        with np.load(path, allow_pickle=False) as data:
            scores[arm] = dict(data)
    for arm, arrays in scores.items():
        for name, values in arrays.items():
            if values.shape != (len(plan["ids"]),) or not np.isfinite(values).all():
                raise ValueError(f"{arm}/{name} does not have one finite score per clip")
    return plan, swaps, scores


def effects(a, b):
    rows = {}
    for key in ERRORS:
        generated = a[key] - b[key]
        swapped = a[f"swap_{key}"] - b[f"swap_{key}"]
        reconstructed = a[f"recon_{key}"] - b[f"recon_{key}"]
        rows[key] = generated
        rows[f"recon_{key}"] = reconstructed
        rows[f"swap_gap_{key}"] = swapped - generated
        if key.endswith("_cm_per_step"):
            rows[f"generation_gap_{key}"] = generated - reconstructed
    for key in ("hand_speed", "body_speed", "hand_accel", "body_accel"):
        rows[key] = a[key] - b[key]
    return rows


def collect(directories):
    plan_base, swap_base, _ = load(directories[0])
    ids = plan_base["ids"]
    groups = [group("phoenix", name) for name in ids]
    repeated = {}
    for directory in directories:
        plan, swaps, scores = load(directory)
        for key in ("ids", "train_size", "source", "pre", "codec", "flow", "batch", "script_sha256"):
            if plan_base[key] != plan[key]:
                raise ValueError(f"Different {key} in {directory}")
        for key in ("indices", "lengths"):
            if swap_base[key] != swaps[key]:
                raise ValueError(f"Different caption swaps or lengths in {directory}")
        seed = plan["seed"]
        if seed in repeated:
            raise ValueError(f"Repeated seed {seed}")
        repeated[seed] = scores
    names = {arm for scores in repeated.values() for arm in scores}
    results = {}
    for arm, control in CONTRASTS:
        if {arm, control} <= names:
            results[f"{arm}_minus_{control}"] = {
                seed: effects(scores[arm], scores[control])
                for seed, scores in repeated.items() if arm in scores and control in scores
            }
    interaction = {}
    for seed, scores in repeated.items():
        if {"block_jepa", "block_pose", "joint_jepa", "joint_pose"} <= scores.keys():
            block = effects(scores["block_jepa"], scores["block_pose"])
            joint = effects(scores["joint_jepa"], scores["joint_pose"])
            interaction[seed] = {key: block[key] - joint[key] for key in block}
    results["objective_mask_interaction"] = interaction
    summary = {}
    for contrast, seed_effects in results.items():
        if seed_effects:
            summary[contrast] = {
                key: summarize_clip_effects({s: v[key] for s, v in seed_effects.items()}, groups)
                for key in next(iter(seed_effects.values()))
            }
    return {
        "cohort_size": len(ids),
        "broadcast_clusters": len(set(groups)),
        "sources": [str(directory) for directory in directories],
        "clip_ci_scope": "Broadcast-cluster bootstrap at fixed seed(s), duration and caption swaps.",
        "contrasts": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.directories)
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
