"""Score paired PHOENIX validation poses saved by diagnose_phoenix."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from slp.evaluation.metrics import cluster_bootstrap_ci
from slp.evaluation.smplx_fk import SMPLXJoints

from ..backbone.scoring import hand_kinematics, score_tracks, sequence_joints
from ..backbone.soke_eval import write_json

PAIRINGS = {
    "generation_minus_codec": ("flow_best_fixed", "codec_c3"),
    "predicted_minus_oracle_length": ("flow_best_predicted", "flow_best_fixed"),
    "swapped_minus_correct_caption": ("flow_best_swapped", "flow_best_fixed"),
    "flow_latest_minus_best": ("flow_latest_fixed", "flow_best_fixed"),
    "reconstruction_c3_minus_c2": ("codec_c3", "codec_c2"),
    "generated_c3_minus_c2": ("flow_best_fixed", "flow_best_fixed_c2_decoder"),
}


def load_archive(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(keys):
            raise ValueError(f"Clip IDs differ in {path}")
        poses = [archive[k] for k in keys]
    if any(x.ndim != 2 or x.shape[1] != 133 or not len(x) or not np.isfinite(x).all()
           for x in poses):
        raise ValueError(f"Invalid SOKE pose in {path}")
    return poses


def duration_stats(reference, error):
    values = {}
    for lo, hi in ((0, 64), (64, 96), (96, 128), (128, np.inf)):
        samples = error[(reference >= lo) & (reference < hi)]
        if len(samples):
            label = f"{lo}+" if np.isinf(hi) else f"{lo}-{hi-1}"
            values[label] = {"clips": len(samples), "mae": float(np.abs(samples).mean()),
                             "bias": float(samples.mean())}
    return values


def score_diagnostics(out, device):
    meta = json.loads((out/"manifest.json").read_text())
    if meta["split"] != "val" or meta["expression"] != "neutral_both":
        raise ValueError("Expected controlled manual-only diagnostics on PHOENIX dev")
    keys, per_arm = meta["ids"], {}
    if len(keys) != len(set(keys)) or len(keys) != meta["clips"]:
        raise ValueError("Invalid diagnostic clip manifest")
    fk = SMPLXJoints(device=device)
    reference = load_archive(out/"reference.npz", keys)
    frames = np.array([len(p) for p in reference])
    if not np.array_equal(frames, meta["reference_frames"]):
        raise ValueError("Reference lengths differ from the diagnostic manifest")
    targets = sequence_joints(reference, fk)
    ref_dyn = np.array([hand_kinematics(track) for track in targets]).mean(0)
    metrics = {}
    for arm in meta["arms"]:
        preds = load_archive(out/f"{arm}.npz", keys)
        delta = np.array([len(p) for p in preds]) - frames
        if arm != "flow_best_predicted" and np.any(delta):
            raise ValueError(f"Fixed-duration intervention {arm} changed frame lengths")
        track = sequence_joints(preds, fk)
        per_arm[arm] = score_tracks(track, targets, diagnostics=True)
        dynamics = np.array([hand_kinematics(points) for points in track])
        per_arm[arm]["hand_speed_m_per_frame"] = dynamics[:, 0]
        per_arm[arm]["hand_accel_m_per_frame_sq"] = dynamics[:, 1]
        per_arm[arm]["duration_bias_frames"] = delta
        metrics[arm] = {key: float(value.mean()) for key, value in per_arm[arm].items()}
        metrics[arm].update(hand_speed_ratio=float(dynamics[:, 0].mean() / ref_dyn[0]),
                            hand_accel_ratio=float(dynamics[:, 1].mean() / ref_dyn[1]),
                            duration_mae_frames=float(np.abs(delta).mean()),
                            duration_bins=duration_stats(frames, delta))
        if arm == "flow_best_predicted":
            metrics[arm]["constant_train_median_mae_frames"] = float(np.abs(frames - meta["train_median_frames"]).mean())
        np.savez_compressed(out/f"{arm}.metrics.npz", ids=keys, **per_arm[arm])
        print("Scoring complete", arm, json.dumps(metrics[arm]), flush=True)

    clusters = [k.rsplit("-", 1)[0] for k in keys]
    comparisons = {}
    for label, (a, b) in PAIRINGS.items():
        report = {}
        for metric in ("soke_dtw_jpe_body", "soke_dtw_jpe_hand", "soke_dtw_pa_jpe_hand",
                       "hand_jpe_per_step_mm", "wrist_mpjpe_mm", "fingertip_wrist_relative_mpjpe_mm"):
            diff = per_arm[a][metric] - per_arm[b][metric]
            mean, lo, hi, _ = cluster_bootstrap_ci(diff, clusters)
            report[metric] = {"difference": mean, "ci95_broadcast_bootstrap": [lo, hi]}
        comparisons[label] = report
    write_json(out/"diagnostic_metrics.json", {
        "split": meta["split"], "clips": len(keys), "broadcast_clusters": len(set(clusters)),
        "bootstrap_replicates": 4000, "aggregate": metrics, "paired": comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    score_diagnostics(args.output, args.device)


if __name__ == "__main__":
    main()
