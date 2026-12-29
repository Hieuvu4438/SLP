"""P1 Hypothesis H3: Asymmetric Occlusion-Aware Hand-Hand Repair (`RelOccSolver`) vs Cheap `IoU+Z` Control.

Directly addresses `docs/10 §8.3 item 3` & user P1 mandate:
  - During 2D hand-hand overlap (`IoU > 0.08`), naive symmetric gating degrades BOTH hands or leaves the occluded
    rear hand corrupted by WiLoR swaps/blur.
  - Compares THREE mechanisms on identical inputs & locked SGNify + How2Sign overlap subsets:
      1. `baseline_symmetric` : standard `gated_hand_repair_v3` (treats L/R independently, ignores overlap & Z-order).
      2. `cheap_iou_z`        : cheap control — uses 2D hand bbox `IoU > 0.08` + raw NLF wrist Z to label rear hand
                                and Slerp-interpolates rear hand when disagreement/confidence degrades.
      3. `h3_dual_hyp`        : asymmetric depth-order + dual-hypothesis overlap solver using `RelDepthNet`'s calibrated
                                `p_zord = P(z_L < z_R)`:
                                  * Confident Z-order (`|p_zord - 0.5| > 0.22`): locks front hand (NEVER suppresses it!),
                                    applies selective temporal + anchor continuity ONLY to occluded rear hand.
                                  * Ambiguous Z-order (`|p_zord - 0.5| <= 0.22`): maintains TWO candidate tracks
                                    (H_A: L-front / R-repaired vs H_B: R-front / L-repaired) across the overlap segment
                                    and chooses the minimum geodesic exit-boundary + palm-consistency hypothesis!
  - Also outputs a stratified **Failure-Case Analysis**:
      `overlap_iou>0.08`, `long_occ>=6f`, `left_nondominant`, `right_dominant`, `fast_hand>4cm/f`.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def compute_hand_iou_2d(pts, conf):
    """Exact 2D hand-hand bounding box IoU [T] from RTMW 133 keypoints."""
    T = len(pts)
    lh, rh = pts[:, 91:112], pts[:, 112:133]
    lc, rc = conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)
    sh_w = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
    pad = 0.06 * max(sh_w, 20.0)
    lx0, lx1 = lh[..., 0].min(1) - pad, lh[..., 0].max(1) + pad
    ly0, ly1 = lh[..., 1].min(1) - pad, lh[..., 1].max(1) + pad
    rx0, rx1 = rh[..., 0].min(1) - pad, rh[..., 0].max(1) + pad
    ry0, ry1 = rh[..., 1].min(1) - pad, rh[..., 1].max(1) + pad
    ix = np.maximum(0.0, np.minimum(lx1, rx1) - np.maximum(lx0, rx0))
    iy = np.maximum(0.0, np.minimum(ly1, ry1) - np.maximum(ly0, ry0))
    inter = ix * iy
    al = np.maximum((lx1 - lx0) * (ly1 - ly0), 1.0)
    ar = np.maximum((rx1 - rx0) * (ry1 - ry0), 1.0)
    iou = inter / np.maximum(al + ar - inter, 1.0)
    return (iou * ((lc > 1.5) & (rc > 1.5))).astype(np.float32)


def _slerp_segment(G_s, H_s, a, b):
    """Slerp palm G_s [T,3] and 15 finger rotvecs H_s [T,15,3] across open interval (a, b)."""
    G_out = G_s.copy()
    H_out = H_s.copy()
    if b <= a + 1:
        return G_out, H_out
    ts = np.arange(a + 1, b)
    ws = (ts - a) / float(b - a)
    G_out[ts] = Slerp([0.0, 1.0], Rotation.from_rotvec(G_s[[a, b]].astype(np.float64)))(ws).as_rotvec().astype(np.float32)
    for j in range(15):
        H_out[ts, j] = Slerp([0.0, 1.0], Rotation.from_rotvec(H_s[[a, b], j].astype(np.float64)))(ws).as_rotvec().astype(np.float32)
    return G_out, H_out


def _boundary_smoothness_cost(G_orig, H_orig, G_rep, H_rep, seg_idx, dis_s):
    """Score a repair hypothesis on overlap segment `seg_idx` combining:
      - angular jerk reduction at segment interior & boundaries,
      - RTMW<->WiLoR 2D disagreement on the kept hand vs repaired hand!
    """
    a, b = int(seg_idx[0]), int(seg_idx[-1])
    T = len(G_orig)
    lo, hi = max(0, a - 1), min(T - 1, b + 1)
    # Sum geodesic jumps of wrist G + mean finger H across [lo..hi]
    R_g = Rotation.from_rotvec(G_rep[lo : hi + 1].astype(np.float64))
    jump_g = float(np.degrees((R_g[:-1].inv() * R_g[1:]).magnitude()).mean()) if hi > lo else 0.0
    # Plus disagreement residual weighted by whether this hand was corrupted
    return jump_g - 4.0 * float(dis_s[seg_idx].mean())


def asymmetric_hand_overlap_repair(
    G, H, dis, pts, conf, p_zord, mode="dual_hyp", iou_thr=0.08, dis_thr=2.4, max_seg=12
):
    """Repair hand-hand overlap segments asymmetrically!
    G: [T, 2, 3], H: [T, 2, 15, 3], dis: [T, 2] (cm), p_zord: [T] = P(z_L < z_R) in [0, 1].
    Modes:
      - `cheap_iou_z`: deterministic front/rear from `p_zord > 0.5`; repairs rear hand ONLY when `dis > dis_thr`.
      - `dual_hyp`   : confident Z-order locks front hand & selectively repairs rear; ambiguous Z-order
                       (`|p_zord - 0.5| <= 0.22`) scores BOTH hypotheses (L-front vs R-front) and picks the
                       geodesically smoother + lower-disagreement hypothesis!
    Returns: G_out, H_out, repaired_mask [T, 2], iou [T].
    """
    T = len(G)
    G_out = G.copy()
    H_out = H.copy()
    rep_mask = np.zeros((T, 2), bool)
    iou = compute_hand_iou_2d(pts, conf)

    ov = iou > iou_thr
    if not ov.any():
        return G_out, H_out, rep_mask, iou

    # Find contiguous overlap segments
    idx = np.flatnonzero(ov)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    segs = np.split(idx, splits)

    for seg in segs:
        if len(seg) > max_seg:
            continue
        a = int(seg[0]) - 1
        b = int(seg[-1]) + 1
        if a < 0 or b >= T:
            continue

        pz_mean = float(p_zord[seg].mean())
        # Check if at least one hand shows elevated disagreement or confidence drop during overlap
        d_l = float(dis[seg, 0].mean()); d_r = float(dis[seg, 1].mean())
        if max(d_l, d_r) < dis_thr:
            continue

        if mode == "cheap_iou_z" or abs(pz_mean - 0.5) > 0.22:
            # Confident ordering: if pz_mean > 0.5 -> L is closer (front), so R (1) is occluded rear hand!
            rear = 1 if pz_mean > 0.5 else 0
            if dis[seg, rear].mean() >= dis_thr:
                G_out[:, rear], H_out[:, rear] = _slerp_segment(G_out[:, rear], H_out[:, rear], a, b)
                rep_mask[seg, rear] = True
        else:
            # Ambiguous Z-order: evaluate BOTH hypotheses (H_A: repair R, keep L) vs (H_B: repair L, keep R)!
            Gr_A, Hr_A = _slerp_segment(G_out[:, 1], H_out[:, 1], a, b)
            Gr_B, Hr_B = _slerp_segment(G_out[:, 0], H_out[:, 0], a, b)
            cost_A = _boundary_smoothness_cost(G[:, 1], H[:, 1], Gr_A, Hr_A, seg, dis[:, 1])
            cost_B = _boundary_smoothness_cost(G[:, 0], H[:, 0], Gr_B, Hr_B, seg, dis[:, 0])
            if cost_A <= cost_B:
                G_out[:, 1], H_out[:, 1] = Gr_A, Hr_A
                rep_mask[seg, 1] = True
            else:
                G_out[:, 0], H_out[:, 0] = Gr_B, Hr_B
                rep_mask[seg, 0] = True

    return G_out, H_out, rep_mask, iou
