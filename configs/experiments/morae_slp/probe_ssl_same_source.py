"""Measure whether changing the caption moves a shared source in the correct direction."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.diagnose_generation import RUNS, group, sample
from configs.experiments.morae_slp.probe_ssl_rollout_metric import (
    HAND, MODES, cosines, describe, dev_segments, fit_metric, metrics_summary, pair_segments,
)
from configs.experiments.morae_slp.wrist_chart_pilot import cache_text
from methods.morae_slp.method import Method
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.tracking.run import RunContext


def generate(corpus, meta, pairs, seed):
    tag, subdir, temperature = RUNS[0 if corpus == "phoenix" else 1]
    run = Path("outputs/runs") / f"morae_v2ctrl_{tag}" / "morae_slp" / subdir
    cfg = load_yaml(run / "config.yaml")
    cfg["method"]["device"] = "cuda"
    dev = load_sign_smplx_split(cfg, "val")
    lookup = {row["name"]: row for row in dev.inputs}
    rows = [lookup[meta[i][0]] for i in pairs[:, :2].ravel()]
    source = Method(cfg, RunContext(run, seed, logging.getLogger("fixed_source")))
    source.load_checkpoint(run / "checkpoints/model.pt")
    _, lengths = cache_text(source, rows)
    original = np.asarray(lengths).reshape(-1, 2)
    common = np.rint(original.mean(1)).astype(int).repeat(2).tolist()
    donor = np.arange(len(rows)).reshape(-1, 2)[:, ::-1].ravel().tolist()
    prediction = sample(source, rows, donor, temperature, fixed_lengths=common)
    for key in ("correct", "swap"):
        if [len(pose) for pose in prediction[key]] != common:
            raise RuntimeError("Generation failed to preserve common predictive durations")
    return prediction, common[::2], str(run)


def contrast(pose, bounds):
    features = np.stack([describe(x, span) for x, span in zip(pose, bounds, strict=True)])
    return features.reshape(-1, 2, 133, MODES)


def report(corpus, root, ridge, seed):
    metrics, count = fit_metric(root, ridge, seed)
    meta, clean, _ = dev_segments(corpus, root, align=False)
    pairs = pair_segments(meta, clean, seed + 1, phase_tolerance=.10)
    if not len(pairs):
        raise ValueError(f"No duration- and phase-matched pairs for {corpus}")
    i, j, neighbors = pairs.T
    prediction, lengths, run = generate(corpus, meta, pairs, seed)
    phase = [(np.asarray(meta[a][4]) + np.asarray(meta[b][4])) / 2.
             for a, b in zip(i, j, strict=True)]
    windows = np.asarray(phase).repeat(2, axis=0)
    correct = contrast(prediction["correct"], windows)
    swapped = contrast(prediction["swap"], windows)
    gold = clean[i] - clean[j]
    # A and B serve as separate noise draws. Their oriented differences estimate
    # the caption effect with the same noise and duration on each side.
    a = correct[:, 0] - swapped[:, 0]
    b = swapped[:, 1] - correct[:, 1]
    effects = {
        "two_fixed_sources_mean": (a + b) / 2.,
        "independent_sources": correct[:, 0] - correct[:, 1],
        "first_fixed_source": a,
        "second_fixed_source": b,
    }
    hand = gold[:, HAND].reshape(len(i), -1).astype(np.float64)
    proximal = gold[:, :30].reshape(len(i), -1).astype(np.float64)
    names = [(meta[a][0], meta[b][0]) for a, b in zip(i, j, strict=True)]
    clusters = [tuple(sorted((group(corpus, a), group(corpus, b)))) for a, b in names]
    results, per_pair = {}, {}
    for branch, diff in effects.items():
        fingers = diff[:, HAND].reshape(len(i), -1).astype(np.float64)
        upper = diff[:, :30].reshape(len(i), -1).astype(np.float64)
        scores = {name: cosines(fingers, hand, metric) for name, metric in metrics.items()}
        scores["proximal_only"] = cosines(upper, proximal, np.eye(upper.shape[1]))
        per_pair[branch] = {name: values.tolist() for name, values in scores.items()}
        by_subset = {}
        for key, mask in (("all", neighbors >= 0), ("shared_neighbor", neighbors >= 1)):
            if not mask.any():
                continue
            labels = [[row[end] for row, flag in zip(clusters, mask, strict=True) if flag]
                      for end in (0, 1)]
            records = {}
            for metric, values in scores.items():
                comparison = [
                    metrics_summary(values[mask], scores["euclidean"][mask], ids) for ids in labels
                ]
                merged = comparison[0]
                for stat in ("cosine_delta_vs_euclidean", "correct_delta_vs_euclidean"):
                    merged[stat][1] = min(row[stat][1] for row in comparison)
                    merged[stat][2] = max(row[stat][2] for row in comparison)
                records[metric] = merged
            absolute_size = np.linalg.norm(fingers[mask], axis=-1).mean()
            reference_size = np.linalg.norm(hand[mask], axis=-1).mean()
            by_subset[key] = {
                "pairs": int(mask.sum()),
                "contrast_size_ratio": float(absolute_size / reference_size),
                "metrics": records,
            }
        results[branch] = by_subset
    return {
        "run": run, "fit_windows": count, "dev_windows": len(meta), "summary": results,
        "pairs": names, "pair_lengths": lengths, "pair_phases": [x.tolist() for x in phase],
        "pair_shared_neighbors": neighbors.tolist(), "per_pair": per_pair,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", nargs="+", choices=("phoenix", "csl"), default=["phoenix", "csl"])
    parser.add_argument("--root", type=Path, default=Path("outputs/morae_slp/receiver_oof"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=431)
    args = parser.parse_args()
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be positive and finite")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    result = {"ridge_trace_scale": args.ridge, "seed": args.seed, "corpora": {}}
    for corpus in args.corpora:
        result["corpora"][corpus] = report(corpus, args.root / corpus, args.ridge, args.seed)
        print(corpus, result["corpora"][corpus]["summary"]["two_fixed_sources_mean"], flush=True)
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
