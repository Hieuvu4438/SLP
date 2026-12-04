"""Factorial oracle audit of global palm orientation and local finger articulation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    PHASE,
    fit_clock,
    interval,
    sample,
    sentence_key,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats

WRIST = slice(24, 30)
FINGERS = slice(30, 120)
ALIGNMENT = slice(12, 24)
CHAINS = ((1, 4, 6, 8), (2, 5, 7, 9))


def global_wrist(pose: np.ndarray, side: int) -> tuple[Rotation, Rotation]:
    """Use the SOKE upper-body indexing with a fixed lower spine and root."""
    collar, shoulder, elbow, wrist = CHAINS[side]
    joint = pose[:, :30].reshape(len(pose), 10, 3)
    parent = (Rotation.from_rotvec(joint[:, collar]) *
              Rotation.from_rotvec(joint[:, shoulder]) *
              Rotation.from_rotvec(joint[:, elbow]))
    return parent, parent * Rotation.from_rotvec(joint[:, wrist])


def transplanted_wrists(generated: np.ndarray, source: np.ndarray) -> np.ndarray:
    result = []
    for side in range(2):
        parent, _ = global_wrist(generated, side)
        _, desired = global_wrist(source, side)
        result.append((parent.inv() * desired).as_rotvec())
    return np.concatenate(result, axis=1)


def matched_reference(generated: np.ndarray, target: np.ndarray) -> np.ndarray:
    reference, moving = [sample(x, np.linspace(0, len(x) - 1, FRAMES))
                         for x in (generated, target)]
    warp = fit_clock(reference[:, ALIGNMENT], moving[:, ALIGNMENT])
    onto_gen = np.interp(np.linspace(0, PHASE[-1], len(generated)), PHASE, warp)
    return sample(target, onto_gen * (len(target) - 1) / PHASE[-1])


def oracle(prediction, correct, distractor, mean, std) -> dict:
    body = prediction * std + mean
    true, wrong = [matched_reference(prediction, t) for t in (correct, distractor)]
    wrist = prediction.copy()
    wrist[:, WRIST] = (transplanted_wrists(body, true * std + mean)
                        - mean[WRIST]) / std[WRIST]
    finger = prediction.copy()
    finger[:, FINGERS] = true[:, FINGERS]
    joint = wrist.copy()
    joint[:, FINGERS] = true[:, FINGERS]
    decoy = wrist.copy()
    decoy[:, FINGERS] = wrong[:, FINGERS]
    return {"true_global_wrist": wrist, "true_finger": finger,
            "true_global_wrist_and_finger": joint,
            "true_global_wrist_wrong_finger": decoy}


def bootstrap(stats: dict, reference: dict, clusters: dict) -> dict:
    x = np.stack([stats[k] - reference[k] for k in stats], axis=1)
    points = np.stack([x[ids].mean(axis=0) for ids in clusters.values()])
    draw = np.random.default_rng(187).integers(len(points), size=(5000, len(points)))
    return interval(points, draw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clips", type=int, default=64)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    val = load_sign_smplx_split(cfg, "val")
    index = {row["name"]: i for i, row in enumerate(val.inputs)}
    with np.load(args.generation, allow_pickle=False) as f:
        selected = sorted(np.random.default_rng(88).choice(f.files, args.clips, replace=False))
        pred = [f[name] for name in selected]
    native = [index[name] for name in selected]
    row = [val.inputs[i] for i in native]
    target = [val.targets[i] for i in native]
    mean, std = soke_stats()
    cohorts = defaultdict(list)
    outputs = defaultdict(list)
    # Counterfactual fingers have the same signer ID and similar duration.
    group = defaultdict(list)
    for i, details in enumerate(val.inputs):
        group[details["name"].split("_")[1]].append(i)
    captions = [sentence_key(r) for r in val.inputs]
    cache = dict(zip(native, target, strict=True))
    for t, p, data, correct in zip(range(len(native)), pred, row, target, strict=True):
        sign = data["name"].split("_")[1]
        caption = sentence_key(data)
        candidates = []
        for i in group[sign]:
            if captions[i] == caption or captions[i][1] == caption[1]:
                continue
            if i not in cache:
                cache[i] = val.targets[i]
            candidates.append((abs(len(cache[i]) - len(correct)), i))
        if not candidates:
            raise ValueError("No same-signer, different-caption wrist/finger control")
        _, alt = min(candidates)
        for tag, output in oracle(p, correct, cache[alt], mean, std).items():
            outputs[tag].append(output)
        cohorts[caption].append(t)
    base, _ = evaluate(pred, target)
    result = {"split": "val", "clips": len(native), "source": str(args.generation),
              "metrics": list(base), "baseline": {k: float(x.mean()) for k, x in base.items()},
              "changed": {}}
    arms = {}
    for k, p in outputs.items():
        score, _ = evaluate(p, target)
        arms[k] = score
        result["changed"][k] = {"mean": {m: float(x.mean()) for m, x in score.items()},
                                "delta": bootstrap(score, base, cohorts)}
        print(f"{k}: {result['changed'][k]['mean']}", flush=True)
    wrist = arms["true_global_wrist"]
    finger = arms["true_finger"]
    combined = arms["true_global_wrist_and_finger"]
    result["factorial_interaction"] = bootstrap(
        {k: combined[k] - wrist[k] - finger[k] + base[k] for k in base},
        {k: np.zeros_like(v) for k, v in base.items()}, cohorts,
    )
    result["finger_effect_with_aligned_wrist"] = bootstrap(combined, wrist, cohorts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
