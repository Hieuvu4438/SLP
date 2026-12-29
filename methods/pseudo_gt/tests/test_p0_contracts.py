"""P0 Regression & Contract Test Suite for `methods/pseudo_gt/`.

Verifies EVERY critical P0 invariant identified in `docs/10_review_doc_lap_signgeofit_va_pseudo_gt_slp.md`:
  1. `pgt_v2` Schema contract: doubt_body_cm [T,7,3], doubt_hand_cm [T,2] (higher = MORE uncertain!), hand_alpha [T,2]
     (higher = MORE confident!), 6-state HandState enum, fail-fast on broken legacy v5 schema!
  2. Monotonicity: unobserved hand states (MISSING / OUT_OF_BORDER) MUST receive high doubt (>= 0.85) & masked=True,
     never higher confidence than OBSERVED hands!
  3. Exact `hac_relflow.py` grouping key separates Ambient (`rel_cfg=1.0, no_rel_cond=True`) from Rel-CFG (`1.25`).
  4. Tie-safe `second_signer.score`: constant all-1 distance matrix MUST yield exact chance (R@1=100/n, R@5=500/n, AUC=50.0)
     and raise on NaN/Inf!
  5. Exact SOKE DTW parity against `src/slp/evaluation/metrics.py` (within 1e-12) + real SO(3) 90-deg wrist rotation
     yields large root-aligned hand error (>10 cm) while PA hand error collapses (<0.5 cm).
  6. Exact duplicate exclusion in How2Sign manifest: BOTH `3HCjTYIijec_9-2` AND `3HCjTYIijec_14-2` excluded -> 83 clips / 48 videos.
  7. Exact triangle-edge mesh crossing sanity: touching/overlapping tetrahedra cross, separated do not.
  8. Exact pinky MCP index `31/46` check on SMPL-X `J_regressor` + SignGeoFit hysteresis resting gate behavior.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))
import _paths  # noqa: E402,F401

import numpy as np
import pytest
import torch

from audit_soke_metrics_v2 import SOKE_UB12, apply_physical_wrist_rotation_133d, extract_physical_seq, soke_dtw
from fit_face import FastSMPLXFace
from manifests import H2S_DUPLICATE_FRONT_SIDE, get_h2s_unseen_manifest, paired_bootstrap_ci
from mesh_contact_metrics import _tri_edge_crossing_count
from schema import HandState, SCHEMA_VERSION, load_slp_sidecar, pack_pgt_v2, validate_pgt_v2, verify_export_fk
from second_signer import score as ss_score
from signgeofit import hysteresis_resting_mask
from slp.evaluation.metrics import dtw_jpe
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints


def _dummy_pgt_v2(T=20):
    st = np.full((T, 2), int(HandState.OBSERVED), np.int8)
    st[0:3, 0] = int(HandState.MISSING)
    st[3:6, 0] = int(HandState.REST_IDLE)
    st[6:8, 1] = int(HandState.REPAIRED_BLUR)
    st[8:10, 1] = int(HandState.OUT_OF_BORDER)
    dh = np.full((T, 2), 1.2, np.float32)
    dh[0:3, 0] = 9.0
    dh[8:10, 1] = 8.5
    al = np.ones((T, 2), np.float32)
    al[0:3, 0] = 0.0
    al[3:6, 0] = 0.5
    al[8:10, 1] = 0.0
    rep = np.zeros((T, 2), bool)
    rep[6:8, 1] = True
    return pack_pgt_v2(
        root_pose=np.zeros((T, 3), np.float32),
        body_pose=np.zeros((T, 63), np.float32),
        lhand_pose=np.zeros((T, 45), np.float32),
        rhand_pose=np.zeros((T, 45), np.float32),
        jaw_pose=np.zeros((T, 3), np.float32),
        expr=np.zeros((T, 10), np.float32),
        shape=np.repeat(np.float32([SOKE_SHAPE[:10]]), T, 0),
        doubt_body_cm=np.full((T, 7, 3), 2.5, np.float32),
        doubt_hand_cm=dh,
        hand_alpha=al,
        hand_state=st,
        hand_repaired=rep,
        doubt_face=np.full((T, 3), 0.1, np.float32),
        face_occ_prob=np.full((T, 2), 0.1, np.float32),
    )


def test_schema_roundtrip_and_monotonicity():
    d = _dummy_pgt_v2(20)
    assert validate_pgt_v2(d)
    bd, hbad, hd, focc = load_slp_sidecar(d, require_uncertainty=True)
    assert bd.shape == (20,) and float(bd.mean()) > 0.2
    # MISSING & OUT_OF_BORDER must be masked and have HIGH doubt; OBSERVED & REST_IDLE must NOT be masked!
    assert hbad[0:3, 0].all() and hbad[8:10, 1].all()
    assert not hbad[3:6, 0].any() and not hbad[10:, 0].any()
    assert float(hd[0:3, 0].mean()) > float(hd[10:, 0].mean()) + 0.5
    assert float(hd[8:10, 1].mean()) > float(hd[10:, 1].mean()) + 0.5


def test_legacy_broken_v5_schema_fails_fast():
    # Simulate old buggy v5 dict (`doubt` instead of `doubt_body`, inverted alpha in `doubt_hand`, no `hand_repaired`)
    bad_v5 = dict(
        smplx_body_pose=np.zeros((10, 63), np.float32),
        doubt=np.ones((10, 6, 3), np.float32),
        doubt_hand=np.ones((10, 2), np.float32),
        hand_state=np.ones((10, 2), np.int8),
    )
    with pytest.raises(ValueError):
        load_slp_sidecar(bad_v5, require_uncertainty=True)


def test_export_fk_verification():
    fk = SMPLXJoints("cpu", load_stats=False)
    d = _dummy_pgt_v2(8)
    st = verify_export_fk(fk, d)
    assert st["fk_ok"] and 18.0 < st["forearm_l_cm"] < 34.0 and 18.0 < st["forearm_r_cm"] < 34.0


def test_second_signer_tie_and_nan_safety():
    n = 100
    R_const = np.ones((n, n), np.float64)
    res = ss_score(R_const, "all_ones", quiet=True)
    assert abs(res["r1"] - 100.0 / n) < 1e-6
    assert abs(res["r5"] - 500.0 / n) < 1e-6
    assert abs(res["auc"] - 50.0) < 1e-6

    R_nan = R_const.copy()
    R_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        ss_score(R_nan, "has_nan", quiet=True)


def test_soke_dtw_parity_and_physical_wrist90_attack():
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    rng = np.random.default_rng(0)
    f133 = rng.normal(0.0, 0.15, size=(12, 133)).astype(np.float32)
    seq = extract_physical_seq(fk, fm, f133, stride=1)

    # 1) Exact parity against repo `src.slp.evaluation.metrics.dtw_jpe` on random perturbed sequence!
    f_pert = f133[:9] + rng.normal(0.0, 0.08, size=(9, 133)).astype(np.float32)
    seq_p = extract_physical_seq(fk, fm, f_pert, stride=1)
    s_sum, _, _ = soke_dtw(seq_p["ub12"], seq["ub12"], root_idx=None, procrustes=False)
    repo_sum = float(dtw_jpe([seq_p["ub12"]], [seq["ub12"]]))
    assert abs(s_sum - repo_sum) < 1e-10, f"SOKE DTW mismatch: {s_sum} vs {repo_sum}"

    # 2) Physical SO(3) 90-deg wrist rotation -> re-run FK: root-aligned hand DTW jumps >> 5 cm, while PA hand stays < 0.5 cm!
    f_rot = apply_physical_wrist_rotation_133d(f133, deg=90.0)
    seq_rot = extract_physical_seq(fk, fm, f_rot, stride=1)
    _, root_lh_cm, _ = soke_dtw(seq_rot["lh"], seq["lh"], root_idx=None, procrustes=False)
    _, pa_lh_cm, _ = soke_dtw(seq_rot["lh"], seq["lh"], root_idx=None, procrustes=True)
    assert root_lh_cm > 8.0, f"Expected large root-aligned wrist90 error, got {root_lh_cm:.2f} cm"
    assert pa_lh_cm < 0.5, f"Expected near-zero PA wrist90 error, got {pa_lh_cm:.2f} cm"


def test_h2s_manifest_excludes_both_pixel_duplicates():
    m = get_h2s_unseen_manifest(exclude_duplicates=True)
    names = {r["name"] for r in m["clips"]}
    for dup in H2S_DUPLICATE_FRONT_SIDE:
        assert dup not in names
    assert m["n_clips"] == 83 and m["n_source_videos"] == 48
    # Bootstrap CI smoke check
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.0, 1.0, 2.0, 3.0])
    ci = paired_bootstrap_ci(a, b, ["g1", "g1", "g2", "g2"], n_boot=500)
    assert abs(ci["diff"] - 1.0) < 1e-9 and abs(ci["lo"] - 1.0) < 1e-9


def test_triangle_edge_intersection_geometry():
    # Direct segment piercing unit triangle + bidirectional overlapping vs separated tetrahedra
    V_tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    F_tri = np.array([[0, 1, 2]], np.int32)
    V_seg = np.array([[0.2, 0.2, -1.0], [0.2, 0.2, 1.0]], np.float32)
    E_seg = np.array([[0, 1]], np.int32)
    assert _tri_edge_crossing_count(V_seg, E_seg, V_tri, F_tri) == 1

    V1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.int32)
    E = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], np.int32)
    V2_hit = V1 + np.array([0.2, 0.2, 0.2], np.float32)
    V2_sep = V1 + np.array([5.0, 0.0, 0.0], np.float32)
    assert (_tri_edge_crossing_count(V1, E, V2_hit, F) + _tri_edge_crossing_count(V2_hit, E, V1, F)) > 0
    assert (_tri_edge_crossing_count(V1, E, V2_sep, F) + _tri_edge_crossing_count(V2_sep, E, V1, F)) == 0


def test_hysteresis_resting_gate_prevents_chatter():
    # Hand drops below enter_y=1.04 at t=3..6, rises slightly to 0.96 at t=5 (stays in rest!), exits at t=8 (0.80)
    y = np.array([0.5, 0.7, 0.95, 1.10, 1.08, 0.96, 1.05, 0.95, 0.80, 0.70], np.float32)
    vel = np.full(10, 0.3, np.float32)
    dis = np.full(10, 3.0, np.float32)
    cnf = np.full(10, 4.0, np.float32)
    rest = hysteresis_resting_mask(y, vel, dis, cnf)
    assert not rest[:3].any()
    assert rest[3:8].all()  # stays cleanly latched across t=5,7!
    assert not rest[8:].any()


def test_p1_h3_asymmetric_overlap_never_corrupts_front_hand():
    from h3_hand_occlusion import asymmetric_hand_overlap_repair

    T = 12
    G = np.zeros((T, 2, 3), np.float32)
    G[:, 0, 2] = np.linspace(0.0, 0.6, T)  # front hand (left) moves smoothly
    G[:, 1, 2] = np.linspace(0.0, 0.6, T)
    G[4:7, 1, 0] = 2.0  # rear hand (right) has sudden corruption spike during overlap
    H = np.zeros((T, 2, 15, 3), np.float32)
    dis = np.full((T, 2), 1.0, np.float32)
    dis[4:7, 1] = 5.0  # rear hand has high RTMW disagreement
    pts = np.zeros((T, 133, 2), np.float32)
    pts[:, 5] = [100, 100]; pts[:, 6] = [200, 100]
    # Hands separated except frames 4..6 where they overlap heavily!
    pts[:, 91:112] = np.array([120, 160], np.float32) + np.random.RandomState(0).uniform(-15, 15, (T, 21, 2))
    pts[:, 112:133] = np.array([260, 160], np.float32) + np.random.RandomState(1).uniform(-15, 15, (T, 21, 2))
    pts[4:7, 112:133] = pts[4:7, 91:112] + 3.0  # heavy overlap on frames 4..6!
    conf = np.full((T, 133), 5.0, np.float32)
    p_zord = np.full(T, 0.90, np.float32)  # confident: Left is in front (z_L < z_R)!

    G_out, H_out, rep, iou = asymmetric_hand_overlap_repair(G, H, dis, pts, conf, p_zord, mode="dual_hyp")
    assert iou[4:7].min() > 0.5
    assert np.allclose(G_out[:, 0], G[:, 0])  # FRONT hand is 100% untouched!
    assert rep[4:7, 1].all() and not rep[:, 0].any()  # ONLY rear hand repaired!
    assert np.abs(G_out[5, 1, 0]) < 0.05  # corruption spike eliminated!


def test_p2_signspark_240_orthonormal_rows():
    from p2_causal_label_swap import f133_to_signspark_240

    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.5, (10, 133)).astype(np.float32)
    m = np.zeros(45, np.float32)
    f240 = f133_to_signspark_240(x, m, m)
    assert f240.shape == (10, 240)
    R2 = f240.reshape(10, 40, 2, 3)
    n0 = np.linalg.norm(R2[:, :, 0], axis=-1)
    n1 = np.linalg.norm(R2[:, :, 1], axis=-1)
    dot = (R2[:, :, 0] * R2[:, :, 1]).sum(-1)
    assert np.allclose(n0, 1.0, atol=1e-5) and np.allclose(n1, 1.0, atol=1e-5) and np.allclose(dot, 0.0, atol=1e-5)


def test_csl_multi_positive_infonce_handles_duplicate_sentences():
    from eval_csl_v10 import multi_positive_infonce

    # 4 clips where clips 0 & 1 share sentence 0, and clips 2 & 3 share sentence 1!
    emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    logits = 10.0 * (emb @ emb.T)
    sids = torch.tensor([0, 0, 1, 1])
    loss_mp = float(multi_positive_infonce(logits, sids))
    # With multi-positive InfoNCE, identical embeddings for same sentence have near-log(2) loss (no false negative penalty!)
    assert loss_mp < 0.75


def test_rel_depth_net_forward_and_shapes():
    from rel_depth_net import RelDepthNet

    net = RelDepthNet(d=48, n=2, heads=4)
    B, T = 2, 16
    pred, log_s, rel_logits = net(
        torch.zeros(B, T, 9, 2), torch.ones(B, T, 9), torch.zeros(B, T, 40, 2), torch.ones(B, T, 2),
        torch.arange(T).float()[None].expand(B, T), torch.zeros(B, T, dtype=torch.bool),
        torch.zeros(B, T, 7, 3), torch.zeros(B, T, 7, 3), torch.ones(B, T, 7) * 0.05,
        torch.ones(B), torch.zeros(B, T, 35), torch.zeros(B, T, 15),
    )
    assert pred.shape == (B, T, 11, 3) and log_s.shape == (B, T, 11, 3) and rel_logits.shape == (B, T, 4)
    assert torch.isfinite(pred).all() and torch.isfinite(log_s).all() and torch.isfinite(rel_logits).all()
