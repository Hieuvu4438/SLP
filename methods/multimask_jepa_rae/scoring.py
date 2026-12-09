"""SOKE geometry and paired diagnostics on the same joint and DTW conventions."""

import numpy as np
import torch

from slp.evaluation.metrics import dtw_cost, dtw_path, lowpass_kinematics, pairwise_part_cost
from slp.evaluation.smplx_fk import SMPLXJoints, UPPER_BODY_IDX

from .pose import TIPS, WRISTS


def sequence_joints(poses, fk, block=16):
    """Batch FK across clips, then put reusable joint tracks on CPU for DTW."""
    tracks = []
    for start in range(0, len(poses), block):
        clips = poses[start:start + block]
        ends = np.cumsum([len(x) for x in clips])[:-1]
        points = fk(np.concatenate(clips))
        tracks.extend(zip(*(np.split(x.cpu().numpy(), ends) for x in points), strict=True))
    return tracks


def score_pair(pred, ref, *, diagnostics=False):
    """Match SOKE costs for body and hands and optionally retain path-normalized errors."""
    g, gl, gr = map(torch.as_tensor, pred)
    r, rl, rr = map(torch.as_tensor, ref)
    regions = ((g, r, UPPER_BODY_IDX), (gl, rl, None), (gr, rr, None))
    root_cost = [pairwise_part_cost(p, t, subset) for p, t, subset in regions]
    root = [dtw_cost(cost) for cost in root_cost]
    pa = [dtw_cost(pairwise_part_cost(p, t, sub, "procrustes"))[0] for p, t, sub in regions]
    ua = dtw_cost(pairwise_part_cost(g[:, UPPER_BODY_IDX], r[:, UPPER_BODY_IDX],
                                    align="procrustes"))[0]
    score = {
        "soke_dtw_jpe_body": root[0][0],
        "soke_dtw_jpe_hand": (root[1][0] + root[2][0]) / 2,
        "soke_dtw_pa_jpe_body": pa[0],
        "soke_dtw_pa_jpe_hand": (pa[1] + pa[2]) / 2,
        "soke_dtw_pa_jpe_body_ua": ua,
    }
    if diagnostics:
        jpe_all = dtw_cost(pairwise_part_cost(g, r, None, "root"))
        pa_all = dtw_cost(pairwise_part_cost(g, r, None, "procrustes"))[0]
        score["soke_dtw_jpe_all"] = jpe_all[0]
        score["soke_dtw_pa_jpe_all"] = pa_all
        score["soke_dtw_pa_jpe_avg_full"] = (12 * score["soke_dtw_pa_jpe_body"]
                                             + 42 * score["soke_dtw_pa_jpe_hand"]) / 54
        score["soke_dtw_pa_jpe_avg_ua"] = (12 * score["soke_dtw_pa_jpe_body_ua"]
                                           + 42 * score["soke_dtw_pa_jpe_hand"]) / 54
        score["all_dtw_steps"] = jpe_all[1]
        score["body_dtw_steps"] = root[0][1]
        score["left_hand_dtw_steps"] = root[1][1]
        score["right_hand_dtw_steps"] = root[2][1]
        score["body_jpe_per_step_mm"] = root[0][0] / root[0][1] * 1000
        score["hand_jpe_per_step_mm"] = sum(val / n for val, n in root[1:]) * 500
        i, j = dtw_path(root_cost[0])
        # Use the same body path for wrist location and fingertip timing.
        pg = g[i][:, WRISTS, :] - g[i, :1]
        pr = r[j][:, WRISTS, :] - r[j, :1]
        score["wrist_mpjpe_mm"] = float((pg - pr).norm(dim=-1).mean() * 1000)
        length_p = (pg[:, 0] - pg[:, 1]).norm(dim=-1)
        length_q = (pr[:, 0] - pr[:, 1]).norm(dim=-1)
        score["bimanual_distance_mae_mm"] = float((length_p - length_q).abs().mean() * 1000)
        g_offset = torch.cat((gl[:, TIPS] - gl[:, :1], gr[:, TIPS] - gr[:, :1]), dim=1)
        r_offset = torch.cat((rl[:, TIPS] - rl[:, :1], rr[:, TIPS] - rr[:, :1]), dim=1)
        score["fingertip_wrist_relative_mpjpe_mm"] = float(
            (g_offset[i] - r_offset[j]).norm(dim=-1).mean() * 1000)
    return score


def soke_geometry(predictions, references, *, device, model_dir=None, stats_dir=None):
    fk = SMPLXJoints(device, model_dir=model_dir, stats=stats_dir)
    predicted_tracks = sequence_joints(predictions, fk)
    reference_tracks = sequence_joints(references, fk)
    scores = score_tracks(predicted_tracks, reference_tracks)
    for label, tracks in (("prediction", predicted_tracks), ("reference", reference_tracks)):
        dynamics = np.array([hand_kinematics(track) for track in tracks])
        scores[f"{label}_hand_speed"] = dynamics[:, 0]
        scores[f"{label}_hand_accel"] = dynamics[:, 1]
    return scores


def score_tracks(predictions, references, *, diagnostics=False):
    rows = [score_pair(p, t, diagnostics=diagnostics)
            for p, t in zip(predictions, references, strict=True)]
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def hand_kinematics(track):
    _, left, right = track
    hands = np.concatenate((left - left[:, :1], right - right[:, :1]), axis=1)
    return lowpass_kinematics(hands)
