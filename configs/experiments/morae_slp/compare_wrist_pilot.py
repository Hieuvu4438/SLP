"""Replay pilot EMA checkpoints and compare against SignRAE on the same PHOENIX dev clips."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.diagnose_generation import donors, group
from configs.experiments.morae_slp.diagnose_generation import sample as sample_signrae
from configs.experiments.morae_slp.wrist_chart_pilot import (
    ARMS,
    cache_text,
    feature_parents,
    make_probe_model,
    sample,
    score_arm,
)
from methods.morae_slp.method import Method
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk
from slp.tracking.run import RunContext


def metrics(values, refs, fk, hand_mean, parents, reference_kinematics):
    rows = score_arm(values, refs, fk, hand_mean, parents)
    output = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    output["absolute_hand_speed_clip_ratio"] = output.pop("hand_speed_ratio")
    kin = soke_kinematics(values)
    kinematic_ratios = {name: float(kin[name].mean() / reference_kinematics[name].mean())
                        for name in kin}
    return output, kinematic_ratios


def match_hand_speed(poses, target):
    """Find speed-matched shrinkage towards the SOKE mean (normalized pose zero)."""
    lo, hi = 0.0, 1.0
    original = soke_kinematics(poses)["hand_speed"].mean()
    if target > original:
        raise ValueError("The target speed exceeds the reference, so shrinkage cannot match it")
    for _ in range(9):
        scale = (lo + hi) / 2
        values = [pose * scale for pose in poses]
        speed = soke_kinematics(values)["hand_speed"].mean()
        if speed > target:
            hi = scale
        else:
            lo = scale
    scale = (lo + hi) / 2
    return [pose * scale for pose in poses], scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed-match", action="store_true",
                        help="Replay correct conditions only and match the all-global hand speed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    plan = json.loads((args.pilot / "plan.json").read_text())
    if plan["split"] != "val":
        raise ValueError("Only a PHOENIX validation pilot can be replayed")
    seed = plan["args"]["seed"]
    objective = plan["args"]["objective"]
    config = load_yaml(Path(plan["source"]) / "config.yaml")
    config["method"]["device"] = "cuda"
    cfg_sample = config["method"]["sampler"]
    run = Path(plan["source"])
    dev = load_sign_smplx_split(config, "val")
    lookup = {row["name"]: i for i, row in enumerate(dev.inputs)}
    indices = [lookup[key] for key in plan["dev_ids"]]
    items = [dev.inputs[i] for i in indices]
    refs = [dev.targets[i] for i in indices]
    fk = default_fk("cuda")
    if fk.mean is None:
        fk._load_stats()
    parents = feature_parents(fk.layer)
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    use = ("correct",) if args.speed_match else ("correct", "swap", "null")
    labels = [group("phoenix", row["name"]) for row in items]
    baseline = Method(config, RunContext(run, seed, logging.getLogger("frozen")))
    baseline.load_checkpoint(run / "checkpoints/model.pt")
    perm, counts, cosine = donors(baseline, items)
    text, replayed_lengths = cache_text(baseline, items)
    with np.load(args.pilot / "local_5.npz", allow_pickle=False) as original:
        if original["keys"].tolist() != plan["dev_ids"]:
            raise ValueError("Saved duration IDs do not match the pilot plan")
        lengths = original["lengths"].tolist()
    if replayed_lengths != lengths:
        raise ValueError("The text/duration checkpoint does not replay the pilot archive")
    baseline_outputs = sample_signrae(baseline, items, perm, 1.0, fixed_lengths=lengths)
    if any([len(row) for row in values] != lengths for values in baseline_outputs.values()):
        raise RuntimeError("SignRAE and chart comparison would use different durations")
    del baseline
    wrong = [text[i] for i in perm]
    metrics_by_model, all_stats = {}, {}
    correct_poses = {}
    reference_kinematics = soke_kinematics(refs)
    for chart in ("SignRAE", *ARMS):
        if chart == "SignRAE":
            outputs = baseline_outputs
        else:
            model = make_probe_model(objective, text[0].shape[-1], fk.device)
            model.load_state_dict(torch.load(args.pilot / f"{chart}_ema.pt", map_location="cpu",
                                             weights_only=True))
            model.eval()
            outputs = {name: sample(model, wrong if name == "swap" else text,
                                     items, lengths, chart, fk, hand_mean, parents, seed, 5,
                                     objective, null_text=name == "null")
                       for name in use}
        arm_means = {}
        arm_arrays = {}
        for name in use:
            values, kin = metrics(outputs[name], refs, fk, hand_mean, parents,
                                  reference_kinematics)
            arm_arrays[name] = values
            arm_means[name] = ({key: float(v.mean()) for key, v in values.items()}
                               | {f"soke_{key}_ratio": v for key, v in kin.items()})
            np.savez_compressed(args.output / f"{chart}_{name}.npz", **values, keys=plan["dev_ids"],
                                clusters=labels, lengths=lengths)
        metrics_by_model[chart] = arm_arrays["correct"]
        correct_poses[chart] = outputs["correct"]
        all_stats[chart] = {
            "means": arm_means,
            "delta_vs_correct_mean_ci95": {
                name: {k: list(cluster_bootstrap_ci(v-arm_arrays["correct"][k], labels, 4000)[:3])
                       for k, v in arm_arrays[name].items()} for name in use[1:]},
        }
        print(chart, all_stats[chart]["means"]["correct"], flush=True)
    pairs = {}
    for x, y in (("wrist", "local"), ("global", "local"), ("wrist", "global"),
                 ("wrist", "SignRAE"), ("global", "SignRAE")):
        pairs[x + "_minus_" + y] = {
            k: list(cluster_bootstrap_ci(v-metrics_by_model[y][k], labels, 4000)[:3])
            for k, v in metrics_by_model[x].items()
        }
    result = {
        "split": "val", "pilot": str(args.pilot), "clips": len(refs), "clusters": len(set(labels)),
        "signrae_sampling": {"solver": "euler", "steps": 5, "cfg": 1, "temperature": 1.0,
                             "default_train_config_steps": cfg_sample["steps"]},
        "median_donor_char_cosine": float(np.median(cosine)),
        "median_abs_token_diff": float(np.median(np.abs(counts-counts[perm]))),
        "models": all_stats, "pair_deltas_mean_ci95": pairs,
    }
    if args.speed_match:
        target = soke_kinematics(correct_poses["global"])["hand_speed"].mean()
        frontier = {}
        for name in ("SignRAE", "local"):
            matched, scale = match_hand_speed(correct_poses[name], target)
            values, kin = metrics(matched, refs, fk, hand_mean, parents, reference_kinematics)
            frontier[name] = {
                "scale_towards_mean": scale,
                "kinematic_ratios": kin,
                "means": {key: float(v.mean()) for key, v in values.items()},
                "global_minus_matched_mean_ci95": {
                    key: list(cluster_bootstrap_ci(metrics_by_model["global"][key]-v,
                                                   labels, 4000)[:3])
                    for key, v in values.items()},
            }
            np.savez_compressed(args.output / f"{name}_matched_speed.npz", **values,
                                keys=plan["dev_ids"], clusters=labels, lengths=lengths)
        result["speed_match"] = frontier
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
