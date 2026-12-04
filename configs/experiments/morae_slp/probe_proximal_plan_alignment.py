"""Test whether receiver arm motion can place a fixed gloss sequence more accurately."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.prepare_rwth_timeline import timing
from configs.experiments.morae_slp.probe_articulated_donors import (
    GRID,
    collect,
    corpus_clips,
)
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, sample
from configs.experiments.morae_slp.probe_wrist_hand_factorial import ALIGNMENT
from slp.config import load_yaml
from slp.data.sign_smplx import madis_crop


def segments(arm, means, expected):
    """Monotonic contiguous segmentation, with word order and total duration fixed."""
    n = len(arm)
    low, high = np.triu_indices(n + 1, k=2)
    durations = high - low
    phase = np.linspace(0, 1, GRID)
    start = (low[:, None] + (durations[:, None] - 1) * phase).reshape(-1)
    values = sample(arm, start).reshape(len(low), GRID, arm.shape[-1])
    dp = np.full(n + 1, np.inf)
    dp[0] = 0.
    predecessors = []
    for i, center in enumerate(means):
        cost = .8 * np.square(np.log(durations / max(expected[i], 1.)))
        if center is not None:
            cost += np.square(values - center).mean((1, 2))
        reach = np.full((n + 1, n + 1), np.inf)
        reach[low, high] = cost + dp[low]
        parent = np.argmin(reach, axis=0)
        dp = reach[parent, np.arange(n + 1)]
        predecessors.append(parent)
    if not np.isfinite(dp[-1]):
        raise ValueError("No feasible segmentation")
    path = [n]
    for origin in reversed(predecessors):
        path.append(int(origin[path[-1]]))
    return np.array(path[::-1], dtype=np.float64) / n


def equal_histogram(parts):
    bins = np.linspace(0., 1., FRAMES, endpoint=False) + .5 / FRAMES
    return np.searchsorted(parts[1:-1], bins, side="right")


def measure(path, target):
    return [100 * np.abs(path[1:-1] - target[1:-1]).mean(),
            float((equal_histogram(path) == equal_histogram(target)).mean())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("phoenix", "csl"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--dev-spans", type=Path)
    args = p.parse_args()
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    bank = collect(args, cfg)[0]
    labels = {}
    with np.load(args.generation, allow_pickle=False) as f:
        prediction = dict(f)
    rows, score = [], []
    worlds = ("uniform", "lexical_duration", "generated_arms", "oracle_arms")
    for row, signer, spans, native, pose in corpus_clips(args, cfg, "val"):
        n = len(spans)
        target = timing(spans, native)
        if target is None or n < 2 or n > FRAMES // 2:
            continue
        target = np.r_[0., np.cumsum(target)]
        name = row["name"]
        g = prediction.get(name, prediction.get(name.replace("/", "__")))
        if g is None:
            continue
        arms = [sample(q, np.linspace(0, len(q) - 1, FRAMES))[:, ALIGNMENT]
                for q in (g, madis_crop(pose))]
        centers, times = [], []
        for word, *_ in spans:
            key = (word, signer)
            if key not in labels:
                examples = [v for v in bank[word] if v.signer != signer]
                if len(examples) >= 5:
                    mean = np.stack([v.motion[:, ALIGNMENT] for v in examples]).mean(0)
                    duration = np.median([v.length for v in examples])
                    labels[key] = mean, duration
                else:
                    labels[key] = None, 12.
            z, t = labels[key]
            centers.append(z)
            times.append(t)
        duration = np.array(times) * FRAMES / sum(times)
        landmarks = [np.linspace(0., 1., n + 1), np.r_[0., np.cumsum(duration / FRAMES)]]
        landmarks.extend(segments(a, centers, duration) for a in arms)
        score.append(np.array([measure(q, target) for q in landmarks]))
        rows.append(row)
    if not rows:
        raise ValueError("No clips with calibrated timing for alignment")
    results = np.stack(score)
    report = {"data": args.data, "cohort": len(rows), "known_gloss_order": True,
              "metrics": ["boundary_mae_pct_of_clip", "frame_occurrence_accuracy"],
              "mean": dict(zip(worlds, results.mean(0).tolist(), strict=True)),
              "deltas": {name: paired_intervals(results[:, i] - results[:, 0], rows)
                         for i, name in enumerate(worlds) if i}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
