"""Check whether arms alone predict which repeat-derived warps help the fingers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import yaml

from configs.experiments.morae_slp.probe_shared_clock import (
    PARTS,
    PHASE,
    fit_clock,
    gain,
    interval,
    make_pairs,
    read_poses,
    sample,
    sentence_key,
    signer,
)
from slp.data.sign_smplx import load_sign_smplx_split


def train_pairs(data, count: int) -> list[tuple[int, int]]:
    by_sentence = defaultdict(list)
    for i, row in enumerate(data.inputs):
        by_sentence[sentence_key(row)].append(i)
    eligible = [group for group in by_sentence.values()
                if len({signer(data.inputs[i]) for i in group}) > 1]
    rng = np.random.default_rng(486)
    chosen = rng.choice(len(eligible), min(count, len(eligible)), replace=False)
    result = []
    for k in chosen:
        candidates = [(i, j) for i, j in permutations(eligible[k], 2)
                      if signer(data.inputs[i]) != signer(data.inputs[j])]
        result.append(candidates[rng.integers(len(candidates))])
    return result


def pair_features(reference: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = (part[:, PARTS["arms"]] for part in (reference, moving))
    forward = fit_clock(a, b)
    inverse = fit_clock(b, a)
    aligned = sample(moving, forward)
    reflected = sample(moving, PHASE[-1] - forward[::-1])
    arm_aligned = aligned[:, PARTS["arms"]]
    baseline = np.square(a - b).mean()
    remaining = np.square(a - arm_aligned).mean()
    distance = np.abs(forward - PHASE)
    strain = np.diff(forward)
    cycle = np.abs(np.interp(forward, PHASE, inverse) - PHASE)
    left_speed, right_speed = (np.linalg.norm(np.diff(x, axis=0), axis=1)
                               for x in (a, b))
    features = np.array((
        gain(baseline, remaining),
        np.log1p(baseline),
        np.log1p(remaining),
        distance.mean(),
        distance.max(),
        np.log(strain).std(),
        cycle.mean(),
        cycle.max(),
        np.log1p(left_speed.mean() + right_speed.mean()),
        abs(np.log((left_speed.mean() + 1e-6) / (right_speed.mean() + 1e-6))),
    ))

    fingers = PARTS["fingers"]
    err = [np.square(reference[:, fingers] - x[:, fingers]).mean()
           for x in (moving, aligned, reflected)]
    outcomes = np.array((gain(err[0], err[1]), gain(err[0], err[2])))
    return features, outcomes


def read_pairs(split, pairs):
    poses = read_poses(split, {i for pair in pairs for i in pair})
    rows = [pair_features(poses[i][0], poses[j][0]) for i, j in pairs]
    return tuple(map(np.stack, zip(*rows, strict=True)))


def aggregate(split, pairs, *arrays) -> list[np.ndarray]:
    groups = defaultdict(list)
    for k, (i, _) in enumerate(pairs):
        groups[sentence_key(split.inputs[i])].append(k)
    return [np.stack([a[indices].mean(axis=0) for indices in groups.values()]) for a in arrays]


def run(cfg: dict, count: int) -> dict:
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    pairs = train_pairs(train, count)
    val_pairs = make_pairs(train, val)
    x, y = read_pairs(train, pairs)
    v, outcome = read_pairs(val, val_pairs)
    mean, scale = x.mean(0), x.std(0).clip(1e-5)
    xz, vz = (x - mean) / scale, (v - mean) / scale
    response = y[:, 0] - y[:, 1]
    ridge = 0.1 * len(x) * np.eye(x.shape[1])
    model = np.linalg.solve(xz.T @ xz + ridge, xz.T @ (response - response.mean()))
    prediction = vz @ model + response.mean()
    predictions, arm_gain, measures = aggregate(val, val_pairs, prediction, v[:, 0], outcome)
    improvement = measures[:, 0] - measures[:, 1]
    draws = np.random.default_rng(71).integers(len(improvement), size=(5000, len(improvement)))
    chosen = {}
    for name, values in (("learned", predictions), ("arm_mse_reduction", arm_gain)):
        high = values > np.median(values)
        selected = np.where(high, improvement, 0)
        vx, vy = values[draws], improvement[draws]
        vx -= vx.mean(axis=1, keepdims=True)
        vy -= vy.mean(axis=1, keepdims=True)
        correlations = (vx * vy).sum(axis=1) / (
            np.linalg.norm(vx, axis=1) * np.linalg.norm(vy, axis=1)
        )
        chosen[name] = {
            "pearson_r": float(np.corrcoef(values, improvement)[0, 1]),
            "pearson_ci95": np.quantile(correlations, [0.025, 0.975]).tolist(),
            "high_half_gain_pp": float(improvement[high].mean()),
            "low_half_gain_pp": float(improvement[~high].mean()),
            "selected_gain_over_all_sentences_pp": float(selected.mean()),
        }
    return {
        "train_sentences": len(pairs),
        "val_sentences": len(improvement),
        "split": "train_only_ridge_fit_val_only_readout",
        "response": "finger MSE reduction for correct warp minus reflected warp (pp)",
        "overall": interval(improvement, draws),
        "models": chosen,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-sentences", type=int, default=2500)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    result = run(cfg, args.train_sentences)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
