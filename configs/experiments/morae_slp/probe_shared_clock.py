"""Measure cross-articulator transfer of arm-only temporal registration on CSL-Daily."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from copy import copy
from itertools import permutations
from pathlib import Path

import numpy as np
import yaml
from numba import njit

from slp.data.sign_smplx import load_sign_smplx_split

FRAMES = 61
KNOTS = np.arange(0, FRAMES, 6)
PHASE = np.arange(FRAMES)
OFFSETS = np.arange(6) / 6
MIN_STEP, MAX_STEP, BAND = 3, 12, 12
STRAIN = 0.03
ARC_TIME_FLOOR = 0.20
PARTS = {
    "arms": slice(12, 30),
    "fingers": slice(30, 120),
    "head": [0, 1, 2, 9, 10, 11],
    "jaw": slice(120, 123),
    "expression": slice(123, 133),
}


@njit(cache=True)
def fit_clock(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Map reference time to moving time using arm channels only."""
    cost = np.full((len(KNOTS), FRAMES), np.inf)
    predecessor = np.full(cost.shape, -1)
    cost[0, 0] = 0.0
    for k in range(1, len(KNOTS)):
        right = KNOTS[k]
        for end in range(max(1, right - BAND), min(FRAMES, right + BAND + 1)):
            for step in range(MIN_STEP, MAX_STEP + 1):
                start = end - step
                if start < 0 or not np.isfinite(cost[k - 1, start]):
                    continue
                error = 0.0
                for frame in range(len(OFFSETS)):
                    u = start + OFFSETS[frame] * step
                    left = int(u)
                    fraction = u - left
                    for channel in range(reference.shape[1]):
                        v = (1 - fraction) * moving[left, channel]
                        v += fraction * moving[left + 1, channel]
                        error += (reference[right - len(OFFSETS) + frame, channel] - v) ** 2
                total = cost[k - 1, start] + error / reference.shape[1]
                total += len(OFFSETS) * STRAIN * np.log(step / len(OFFSETS)) ** 2
                if total < cost[k, end]:
                    cost[k, end], predecessor[k, end] = total, start
    mapped_knots = KNOTS.copy()
    for k in range(len(KNOTS) - 1, 0, -1):
        mapped_knots[k - 1] = predecessor[k, mapped_knots[k]]
    return np.interp(PHASE.astype(np.float64), KNOTS, mapped_knots)


def sample(signal: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    left = np.floor(coordinates).astype(int)
    right = np.minimum(left + 1, len(signal) - 1)
    fraction = (coordinates - left)[:, None]
    return (1 - fraction) * signal[left] + fraction * signal[right]


def intrinsic_clock(arms: np.ndarray) -> np.ndarray:
    increments = np.linalg.norm(np.diff(arms, axis=0), axis=1)
    if increments.sum() <= 1e-8:
        return PHASE.astype(np.float64)
    arc = np.r_[0.0, np.cumsum(increments)] / increments.sum()
    return ARC_TIME_FLOOR * PHASE + (1 - ARC_TIME_FLOOR) * arc * (FRAMES - 1)


def read_poses(split, ids: set[int]) -> dict[int, tuple[np.ndarray, int]]:
    raw = copy(split.targets)
    raw.crop = False
    poses = {}
    for i in sorted(ids):
        pose = raw[i]
        fixed = sample(pose, np.linspace(0, len(pose) - 1, FRAMES))
        poses[i] = (fixed - fixed.mean(axis=0), len(pose))
    return poses


def sentence_key(row: dict) -> tuple[str, str]:
    return (" ".join(row["text"].casefold().split()), " ".join(row["gloss"].split()))


def signer(row: dict) -> str:
    return row["name"].split("_")[1]


def make_pairs(train, val) -> list[tuple[int, int]]:
    train_sentences = {sentence_key(row) for row in train.inputs}
    groups = defaultdict(list)
    for i, row in enumerate(val.inputs):
        key = sentence_key(row)
        if key not in train_sentences:
            groups[key].append(i)
    return [
        (i, j)
        for group in groups.values()
        for i, j in permutations(group, 2)
        if signer(val.inputs[i]) != signer(val.inputs[j])
    ]


def matches(val, lengths: dict[int, int], pairs: list[tuple[int, int]]) -> dict[int, int]:
    """A wrong sentence signed by the same donor, nearest by clip and gloss length."""
    by_signer = defaultdict(list)
    keys = {i: sentence_key(val.inputs[i]) for i in lengths}
    for i in lengths:
        by_signer[signer(val.inputs[i])].append(i)
    return {
        j: min(
            (k for k in by_signer[signer(val.inputs[j])] if keys[k] != keys[j]),
            key=lambda k: (
                abs(np.log(lengths[k] / lengths[j]))
                + 0.2 * abs(np.log(len(keys[k][1].split()) / len(keys[j][1].split()))),
                val.inputs[k]["name"],
            ),
        )
        for _, j in pairs
    }


def part_losses(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    return np.array([np.square(reference[:, idx] - candidate[:, idx]).mean()
                     for idx in PARTS.values()])


def interval(values: np.ndarray, draws: np.ndarray) -> dict:
    """All directional measurements for one sentence stay in one bootstrap unit."""
    return {
        "mean": values.mean(axis=0).tolist(),
        "ci95": np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0).tolist(),
    }


def gain(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return 100 * (before - after) / np.maximum(before, 1e-8)


def pilot(cfg: dict) -> dict:
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    pairs = make_pairs(train, val)
    eval_ids = {i for pair in pairs for i in pair}
    poses = read_poses(val, eval_ids)
    decoys = matches(val, {i: length for i, (_, length) in poses.items()}, pairs)
    same, wrong_clock, synthetic, clock_size = [defaultdict(list) for _ in range(4)]
    clocks = {i: intrinsic_clock(pose[:, PARTS["arms"]]) for i, (pose, _) in poses.items()}
    perturbation = 6 * np.sin(2 * np.pi * PHASE / (FRAMES - 1))
    driver = PARTS["arms"]
    for i, j in pairs:
        key = sentence_key(val.inputs[i])
        reference, moving, decoy = (poses[k][0] for k in (i, j, decoys[j]))
        learned = fit_clock(reference[:, driver], moving[:, driver])
        placebo = fit_clock(reference[:, driver], decoy[:, driver])
        # Reflected warp retains the exact distribution of interpolation fractions and slopes.
        reflected = PHASE[-1] - learned[::-1]
        independent = np.interp(clocks[i], clocks[j], PHASE)
        same[key].append(np.stack([
            part_losses(reference, moving),
            part_losses(reference, sample(moving, learned)),
            part_losses(reference, sample(moving, placebo)),
            part_losses(reference, sample(moving, reflected)),
            part_losses(reference, sample(moving, independent)),
        ]))
        wrong_clock[key].append((
            part_losses(reference, decoy),
            part_losses(reference, sample(decoy, placebo)),
        ))
        clock_size[key].append((np.abs(learned - PHASE).mean(),
                                np.abs(placebo - PHASE).mean()))

        shared = sample(reference, PHASE + perturbation)
        asynchronous = sample(reference, PHASE - perturbation)
        asynchronous[:, driver] = shared[:, driver]
        fitted = fit_clock(reference[:, driver], shared[:, driver])
        synthetic[key].append(np.stack([
            part_losses(reference, shared),
            part_losses(reference, sample(shared, fitted)),
            part_losses(reference, asynchronous),
            part_losses(reference, sample(asynchronous, fitted)),
        ]))

    def aggregate(groups):
        return np.stack([np.mean(rows, axis=0) for rows in groups.values()])

    draw = np.random.default_rng(71).integers(len(same), size=(5000, len(same)))
    identity, learned, placebo, reflected, independent = aggregate(same).transpose(1, 0, 2)
    wrong_identity, wrong_aligned = aggregate(wrong_clock).transpose(1, 0, 2)
    shared, corrected_shared, async_, corrected_async = aggregate(synthetic).transpose(1, 0, 2)
    return {
        "dataset": "csl_smplx",
        "split": "val",
        "pair_count_directed": len(pairs),
        "sentence_count": len(same),
        "channels": list(PARTS),
        "driver": "local arm rotations, centered per clip",
        "target": "held-out centered SOKE-normalized SMPL-X channels",
        "phase_frames": FRAMES,
        "knots": KNOTS.tolist(),
        "warp_knots_step_bounds": [MIN_STEP, MAX_STEP],
        "warp_band": BAND,
        "warp_strain": STRAIN,
        "arc_time_floor": ARC_TIME_FLOOR,
        "same_sentence_warp_vs_linear_percent": interval(gain(identity, learned), draw),
        "same_sentence_decoy_warp_vs_linear_percent": interval(gain(identity, placebo), draw),
        "same_sentence_warp_vs_decoy_warp_pp": interval(
            gain(identity, learned) - gain(identity, placebo), draw,
        ),
        "same_sentence_reflected_warp_vs_linear_percent": interval(
            gain(identity, reflected), draw,
        ),
        "same_sentence_warp_vs_reflected_warp_pp": interval(
            gain(identity, learned) - gain(identity, reflected), draw,
        ),
        "same_sentence_independent_arc_clock_vs_linear_percent": interval(
            gain(identity, independent), draw,
        ),
        "same_sentence_independent_arc_clock_vs_reflected_warp_pp": interval(
            gain(identity, independent) - gain(identity, reflected), draw,
        ),
        "different_sentence_warp_vs_linear_percent": interval(
            gain(wrong_identity, wrong_aligned), draw,
        ),
        "synthetic_shared_warp_vs_linear_percent": interval(
            gain(shared, corrected_shared), draw,
        ),
        "synthetic_async_warp_vs_linear_percent": interval(
            gain(async_, corrected_async), draw,
        ),
        "clock_offset_mae_same_and_decoy_phase_frames": interval(aggregate(clock_size), draw),
        "absolute_mse_linear": identity.mean(axis=0).tolist(),
        "absolute_mse_warp": learned.mean(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    result = pilot(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
