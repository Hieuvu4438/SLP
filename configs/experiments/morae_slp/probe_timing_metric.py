"""Test DTW sensitivity to timing errors between arms and fingers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.distance import cdist

from configs.experiments.morae_slp.probe_shared_clock import (
    PARTS,
    interval,
    sample,
    sentence_key,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import dtw_cost, soke_protocol_scores


def timing_regret(reference: np.ndarray, output: np.ndarray) -> np.ndarray:
    arm = cdist(reference[:, PARTS["arms"]], output[:, PARTS["arms"]]) / np.sqrt(18)
    fingers = cdist(reference[:, PARTS["fingers"]], output[:, PARTS["fingers"]]) / np.sqrt(90)
    separate = (dtw_cost(arm)[0] + dtw_cost(fingers)[0]) / 2
    joint = dtw_cost((arm + fingers) / 2)[0]
    return np.array((separate, joint, joint - separate)) / len(reference)


def perturb(clip: np.ndarray, sign: int) -> tuple[np.ndarray, np.ndarray]:
    grid = np.arange(len(clip))
    displacement = sign * 0.1 * grid[-1] * np.sin(2 * np.pi * grid / grid[-1])
    shared = sample(clip, grid + displacement).astype(np.float32)
    async_ = shared.copy()
    async_[:, PARTS["fingers"]] = sample(clip[:, PARTS["fingers"]], grid - displacement)
    return shared, async_


def run(cfg: dict, count: int) -> dict:
    val = load_sign_smplx_split(cfg, "val")
    ids = np.random.default_rng(485).choice(len(val.inputs), count, replace=False)
    chosen = [val.targets[i] for i in ids]
    references = [clip for clip in chosen for _ in (1, -1)]
    common, async_ = map(list, zip(*(perturb(clip, sign) for clip in chosen
                                    for sign in (1, -1)), strict=True))
    values = []
    for outputs in (common, async_):
        own = soke_protocol_scores(outputs, references)
        benchmark = np.stack(((own["jpe_lhand"] + own["jpe_rhand"]) / 2,
                              (own["pa_lhand"] + own["pa_rhand"]) / 2,
                              own["jpe_body"]), axis=1)
        timing = np.stack([timing_regret(ref, pred)
                           for ref, pred in zip(references, outputs, strict=True)])
        values.append(np.concatenate((benchmark, timing), axis=1).reshape(count, 2, 6).mean(1))
    by_sentence = defaultdict(list)
    for i, v in enumerate(ids):
        by_sentence[sentence_key(val.inputs[v])].append([values[0][i], values[1][i]])
    result = np.stack([np.mean(rows, axis=0) for rows in by_sentence.values()])
    draw = np.random.default_rng(411).integers(len(result), size=(5000, len(result)))
    return {
        "dataset": "csl_smplx",
        "split": "val",
        "clips": count,
        "sentences": len(result),
        "metrics": ["hand_jpe", "hand_pa", "body_jpe", "separate_dtw_per_frame",
                    "common_dtw_per_frame", "regret_per_frame"],
        "common": interval(result[:, 0], draw),
        "asynchronous": interval(result[:, 1], draw),
        "asynchronous_minus_common": interval(result[:, 1] - result[:, 0], draw),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=48)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    result = run(cfg, args.clips)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
