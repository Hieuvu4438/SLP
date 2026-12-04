"""Compare oracle finger timing with oracle finger shape on generated CSL poses."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    PARTS,
    PHASE,
    fit_clock,
    interval,
    sample,
    sentence_key,
    signer,
)
from slp.data.sign_smplx import load_sign_smplx_split

ARMS, FINGERS = PARTS["arms"], PARTS["fingers"]


def uniform(clip):
    return sample(clip, np.linspace(0, len(clip) - 1, FRAMES))


def native_phase(phase, length):
    return np.interp(np.linspace(0, FRAMES - 1, length), PHASE, phase) / (FRAMES - 1)


def candidates(prediction, target, decoy):
    g, r, wrong = map(uniform, (prediction, target, decoy))
    g0, r0, wrong0 = (x - x.mean(0) for x in (g, r, wrong))
    clock = fit_clock(g0[:, ARMS], r0[:, ARMS])
    desired = sample(r0[:, FINGERS], clock)
    desired -= desired.mean(axis=0)
    # First perturbation moves only existing finger poses, with a native
    # endpoint-derived oracle alignment and the original output length.
    raw_timing = fit_clock(desired, g0[:, FINGERS])
    reverse = np.interp(PHASE, raw_timing, PHASE)
    changed = prediction.copy()
    changed[:, FINGERS] = sample(prediction[:, FINGERS],
                                 native_phase(raw_timing, len(prediction)) * (len(prediction) - 1))
    # Use two direction calculations for the identity-neutral inverse check.
    direct = fit_clock(g0[:, FINGERS], desired)
    consistency = float(np.mean(np.abs(direct - reverse)))

    native = []
    wrong_clock = fit_clock(g0[:, ARMS], wrong0[:, ARMS])
    for donor, arm_warp in ((target, clock), (decoy, wrong_clock)):
        resynth = prediction.copy()
        along = native_phase(arm_warp, len(prediction)) * (len(donor) - 1)
        resynth[:, FINGERS] = sample(donor[:, FINGERS], along)
        native.append(resynth)
    return (changed, *native), consistency


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    val = load_sign_smplx_split(cfg, "val")
    profile = {row["name"]: i for i, row in enumerate(val.inputs)}
    by_signer = defaultdict(list)
    for i, row in enumerate(val.inputs):
        by_signer[signer(row)].append(i)
    with np.load(args.prediction) as archive:
        physical = [np.asarray(archive[key]) for key in archive.files]
        keys = [profile[key] for key in archive.files]
    poses = {i: val.targets[i] for i in range(len(val.inputs))}
    targets = [poses[i] for i in keys]
    controls = []
    for i in keys:
        row = val.inputs[i]
        others = (j for j in by_signer[signer(row)]
                  if sentence_key(val.inputs[j]) != sentence_key(row))
        control = min(others, key=lambda j: (
            abs(len(poses[i]) - len(poses[j])),
            abs(len(row["gloss"].split()) - len(val.inputs[j]["gloss"].split())),
        ))
        controls.append(poses[control])
    corrected, consistency = zip(*(candidates(p, t, d) for p, t, d in zip(
        physical, targets, controls, strict=True,
    )), strict=True)
    baseline, _ = evaluate(physical, targets)
    arms = {"baseline": baseline}
    for name, sequences in zip(("finger_timing_oracle", "finger_shape_oracle",
                                "wrong_sentence_shape"), zip(*corrected, strict=True), strict=True):
        arms[name], _ = evaluate(list(sequences), targets)
    clusters = defaultdict(list)
    for j, i in enumerate(keys):
        clusters[sentence_key(val.inputs[i])].append(j)
    draws = np.random.default_rng(636).integers(len(clusters), size=(5000, len(clusters)))
    results = {}
    for name, arm in arms.items():
        delta = np.stack([arm[key] - baseline[key] for key in baseline], axis=1)
        by_text = np.stack([delta[indices].mean(axis=0) for indices in clusters.values()])
        results[name] = {"means": {key: float(scores.mean()) for key, scores in arm.items()},
                         "paired_delta": interval(by_text, draws)}
    outcome = {
        "split": "val", "clips": len(physical), "sentences": len(clusters),
        "metrics": list(baseline),
        "mean_clock_cycle_disagreement_frames": float(np.mean(consistency)),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outcome, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
