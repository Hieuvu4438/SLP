"""Cross-readout of arm-matched ASL Citizen quartets with external SMPL-X fits."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from configs.experiments.morae_slp.probe_asl_handshape import (
    choose_hand,
    disjoint,
    gap,
    lexical_edges,
    ms,
    rows,
)
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, interval, sample


def feature(poses, joints) -> tuple | None:
    if (poses.ndim != 3 or poses.shape[1:] != (55, 3) or joints.ndim != 3
            or joints.shape[0] != len(poses) or joints.shape[1] < 55 or len(poses) < 12
            or not np.isfinite(poses).all() or not np.isfinite(joints).all()):
        return None
    arms = joints[:, 16:22].astype(np.float64)
    width = np.linalg.norm(arms[:, 0] - arms[:, 1], axis=-1)
    if np.quantile(width, .1) < .16 or np.quantile(width, .9) > .65:
        return None
    rel = (arms - arms[:, :2].mean(axis=1, keepdims=True)) / width[:, None, None]
    side = choose_hand(rel)
    if side is None:
        return None
    begin = 25 + side * 15
    hand = poses[:, begin:begin + 15]
    # Rotation matrices avoid the discontinuity of the axis-angle coordinate chart.
    hand_r = Rotation.from_rotvec(hand.reshape(-1, 3)).as_matrix().reshape(len(hand), -1)
    shoulder, elbow, wrist = 16 + side, 18 + side, 20 + side
    arm_r = Rotation.from_rotvec(poses[:, [shoulder, elbow, wrist]].reshape(-1, 3))
    arm_r = arm_r.as_matrix().reshape(len(hand), -1)
    sensor_hand = np.concatenate((joints[:, wrist:wrist + 1], joints[:, begin:begin + 15]), axis=1)
    li, lj = np.triu_indices(16, 1)
    hand_d = np.linalg.norm(sensor_hand[:, li] - sensor_hand[:, lj], axis=-1)
    palm = np.linalg.norm(sensor_hand[:, [1, 4, 7, 10, 13]] - sensor_hand[:, :1], axis=-1)
    if np.quantile(palm, .1) < .025:
        return None
    hand_d /= np.maximum(palm.mean(axis=1, keepdims=True), .025)
    active = rel[:, [2 + side, 4 + side]].reshape(len(rel), -1)
    inactive = rel[:, [3 - side, 5 - side]].reshape(len(rel), -1)
    grid = np.linspace(0, len(rel) - 1, FRAMES)
    return (side, len(rel), *[sample(x, grid) for x in [active, inactive, arm_r, hand_r, hand_d]])


def load_val(verified: Path, metadata: Path, requested: set[str]) -> tuple[dict, dict]:
    permitted = {Path(x["Video file"]).stem: (x["ASL-LEX Code"], x["Participant ID"])
                 for x in rows(metadata) if x["ASL-LEX Code"] in requested}
    release_rows = [x for x in rows(verified / "samples.csv")
                    if x["split"] == "val" and x["sample_id"] in permitted]
    shards = sorted((verified / "data").glob("val-*.tar"))
    if not shards:
        raise ValueError("No validation archives available")
    covered = {f"data/{shard.name}" for shard in shards}
    manifest = {x["member"]: x["sha256"] for x in release_rows if x["archive"] in covered}
    motions: dict = defaultdict(dict)
    total = Counter(all_release_matches=len(release_rows), archived_matches=len(manifest))
    for tar in shards:
        with tarfile.open(tar, "r:") as store:
            for member in store:
                if member.name not in manifest:
                    continue
                total["found"] += 1
                content = store.extractfile(member).read()
                if hashlib.sha256(content).hexdigest() != manifest[member.name]:
                    raise ValueError(f"payload digest mismatch for {member.name}")
                with np.load(io.BytesIO(content), allow_pickle=False) as packed:
                    x = feature(packed["poses"], packed["smpl_kp3d"])
                if x is None:
                    total["excluded"] += 1
                    continue
                clip = Path(member.name).stem
                sign, person = permitted[clip]
                if person not in motions[sign]:
                    motions[sign][person] = (*x, clip)
                    total["usable"] += 1
    if total["found"] != len(manifest):
        raise ValueError(f"missing validation samples: loaded {total['found']} of {len(manifest)}")
    return motions, dict(total) | {"archives": sorted(covered)}


def pair_matrix(a, b, c, d) -> tuple:
    costs = []
    for x, y in ((a, c), (b, d), (a, d), (b, c)):
        warp = fit_clock(x[2], y[2])
        costs.append([ms(x[index], sample(y[index], warp)) for index in range(2, 7)]
                     + [np.log(x[1] / y[1]) ** 2])
    v = np.asarray(costs)
    return (float(np.sqrt(v[:, 0].mean())), *[gap(col.tolist()) for col in v.T])


def estimates(used: list) -> dict:
    if not used:
        return {"pairs": 0}
    matrix = np.array([x[3] for x in used])
    margins = matrix[:, 1:]
    signs = (margins > 0).astype(float) + .5 * (margins == 0)
    all_metrics = np.concatenate((signs, margins, matrix[:, :1]), axis=1)
    draw = np.random.default_rng(844).integers(len(used), size=(5000, len(used)))
    return {"pairs": len(used), "estimate": interval(all_metrics, draw),
            "participant_pair_totals": dict(Counter("|".join(r[2]) for r in used))}


def run(edges, poses) -> tuple[dict, list]:
    eligible = {t: [] for t in (.04, .08, .15)}
    comparisons, two_signers = 0, 0
    for a, b in edges:
        people = sorted(set(poses.get(a, {})) & set(poses.get(b, {})))
        two_signers += len(people) >= 2
        trials = []
        for p, q in combinations(people, 2):
            clips = (poses[a][p], poses[b][p], poses[a][q], poses[b][q])
            if len({clip[0] for clip in clips}) != 1:
                continue
            if max(clip[1] for clip in clips) / min(clip[1] for clip in clips) > 1.6:
                continue
            comparisons += 1
            metrics = pair_matrix(*clips)
            if metrics[0] <= .35:
                trials.append((abs(metrics[1]), (p, q), metrics, tuple(x[-1] for x in clips)))
        if trials:
            jitter, pair, metrics, ids = min(trials, key=lambda t: (t[0], t[1]))
            for threshold in eligible:
                if jitter <= threshold:
                    eligible[threshold].append((a, b, pair, metrics, ids))
    chosen = {str(t): disjoint(blocks, 715) for t, blocks in eligible.items()}
    return {
        "two_signers_available": two_signers, "trial_quartets": comparisons,
        "eligible": {str(t): len(b) for t, b in eligible.items()},
        "metric_columns_order": ["active_arm_xyz", "inactive_arm_xyz", "active_arm_rotation",
                                 "local_finger_rotation", "finger_joint_distance", "duration"],
        "result_layout": ["accuracies_in_metric_order", "normalized_margins_in_metric_order",
                          "mean_active_arm_rms_in_shoulder_units"],
        "disjoint_estimates": {t: estimates(x) for t, x in chosen.items()},
    }, chosen["0.08"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = lexical_edges(args.shortlist, args.lexicon)
    pose, counters = load_val(args.release, args.metadata, {x for p in pairs for x in p})
    study, quartets = run(pairs, pose)
    result = {"split": "official val only", "pose_estimator": "ASLCitizen-3D MV-Sign release",
              "clip_loading": counters, "considered_lexicon_edges": len(pairs), **study}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "quartets.json").write_text(json.dumps(quartets, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
