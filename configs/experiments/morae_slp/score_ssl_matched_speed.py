"""Compare completed PHOENIX SSL arms at a common generated hand speed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.compare_wrist_pilot import match_hand_speed
from configs.experiments.morae_slp.diagnose_generation import group
from configs.experiments.morae_slp.pilot_ssl_hand_masks import CONTRASTS, metrics
from configs.experiments.morae_slp.wrist_chart_pilot import feature_parents
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk

ERRORS = ("hand_jpe", "hand_pa", "body_jpe", "hand_jpe_cm_per_step",
          "hand_pa_cm_per_step", "aligned_wrist_deg")


def load_predictions(pilot, arms, ids, lengths):
    predictions = {}
    for arm in arms:
        with np.load(pilot / f"{arm}_predictions.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(ids):
                raise ValueError(f"Wrong PHOENIX cohort in {arm}")
            predictions[arm] = [archive[name] for name in ids]
        if [len(pose) for pose in predictions[arm]] != lengths:
            raise ValueError(f"Inconsistent generated durations in {arm}")
    return predictions


def compare(pilot, out, selected):
    plan = json.loads((pilot / "plan.json").read_text())
    ids = plan["ids"]
    arms = selected or plan["arms"]
    if len(set(arms)) != len(arms) or not set(arms) <= set(plan["arms"]):
        raise ValueError("Select distinct arms from the pilot plan")
    if len(arms) < 2:
        raise ValueError("Select at least two arms")
    unscored = [arm for arm in arms if not (pilot / f"{arm}_scores.npz").is_file()]
    if unscored:
        raise ValueError(f"Wait for completed pilot scores for {unscored}")
    lengths = json.loads((pilot / "caption_swaps.json").read_text())["lengths"]
    cfg = load_yaml(Path(plan["source"]) / "config.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    lookup = {row["name"]: i for i, row in enumerate(dev.inputs)}
    refs = [dev.targets[lookup[name]] for name in ids]
    labels = [group("phoenix", name) for name in ids]
    poses = load_predictions(pilot, arms, ids, lengths)
    speed = {arm: float(soke_kinematics(values)["hand_speed"].mean())
             for arm, values in poses.items()}
    ref_speed = float(soke_kinematics(refs)["hand_speed"].mean())
    anchor = min(speed, key=speed.get)
    target = speed[anchor]

    fk = default_fk("cuda")
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    stats, scores = {}, {}
    out.mkdir(parents=True, exist_ok=False)
    for arm in arms:
        if arm == anchor:
            matched = poses[arm]
            scale = 1.
            with np.load(pilot / f"{arm}_scores.npz", allow_pickle=False) as archive:
                values = dict(archive)
        else:
            matched, scale = match_hand_speed(poses[arm], target)
            values = metrics(matched, refs, fk, hand_mean, parents)
        actual = float(values["hand_speed"].mean())
        if not np.isclose(actual, target, atol=1e-5, rtol=.01):
            raise RuntimeError(f"{arm} did not reach the common speed: {actual} vs {target}")
        scores[arm] = values
        stats[arm] = {"scale": scale, "original_hand_speed_ratio": speed[arm] / ref_speed,
                      "matched_hand_speed_ratio": actual / ref_speed,
                      **{key: float(values[key].mean()) for key in ERRORS}}
        np.savez_compressed(out / f"{arm}_predictions.npz", **dict(zip(ids, matched, strict=True)))
        print(arm, stats[arm], flush=True)

    paired = {}
    for arm, control in CONTRASTS:
        if arm in scores and control in scores:
            paired[f"{arm}_minus_{control}"] = {
                key: list(cluster_bootstrap_ci(scores[arm][key] - scores[control][key], labels)[:3])
                for key in ERRORS
            }
    report = {"pilot": str(pilot), "clip_count": len(ids), "slowest_arm": anchor,
              "target_hand_speed_ratio": target / ref_speed, "arms": stats, "paired": paired}
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.pilot, args.output, args.arms)


if __name__ == "__main__":
    main()
