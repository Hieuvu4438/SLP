"""Exact differentiable monotonic Banded Soft-DTW Divergence and 3D articulated signing risk.

Implements:
  - Banded Soft-DTW via GPU-vectorized anti-diagonal wavefront DP (Cuturi & Blondel, ICML 2017)
  - Soft-DTW Divergence D_gamma(x, y) = SDTW(x, y) - 0.5*(SDTW(x, x) + SDTW(y, y)) >= 0
    (Blondel et al., ICML 2021) — eliminates minimum-bias shrinkage toward static poses.
  - Full 3D SOKE articulated frame-pair cost over all 12 upper-body joints (pelvis-relative),
    both 21-point regressed hands (wrist-relative, fingertip-weighted), 15-D wrist-to-body
    relations, and palm normals, plus multi-scale log-speed/acceleration distribution matching.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from slp.evaluation.smplx_fk import UPPER_BODY_IDX

from ..core.geometry.fk import (
    FINGERTIP_IDX,
    HAND_INDEX_MCP_IDX,
    HAND_PINKY_MCP_IDX,
    HAND_WRIST_IDX,
    LWRIST_JOINT_IDX,
    NECK_JOINT_IDX,
    NOSE_JOINT_IDX,
    PELVIS_JOINT_IDX,
    RWRIST_JOINT_IDX,
)


def _softmin3(a: Tensor, b: Tensor, c: Tensor, gamma: float) -> Tensor:
    """Numerically stable, NaN-free-gradient soft-minimum of three tensors (gamma > 0)."""
    m = torch.minimum(torch.minimum(a, b), c)
    finite = torch.isfinite(m)
    m_safe = torch.where(finite, m, torch.zeros_like(m))
    inv_g = -1.0 / float(gamma)

    def _safe_exp(x: Tensor) -> Tensor:
        ok = torch.isfinite(x) & finite
        x_clean = torch.where(ok, x, m_safe)
        return torch.where(ok, torch.exp(((x_clean - m_safe) * inv_g).clamp(-80.0, 0.0)), torch.zeros_like(x))

    s = _safe_exp(a) + _safe_exp(b) + _safe_exp(c)
    out = m_safe - float(gamma) * torch.log(s.clamp_min(1e-30))
    return torch.where(finite, out, torch.full_like(out, float("inf")))


def banded_soft_dtw(
    cost: Tensor,
    lengths: Tensor,
    *,
    gamma: float = 0.1,
    band: int = 10,
) -> Tensor:
    """Differentiable monotonic Sakoe-Chiba banded Soft-DTW cost normalized by sequence length.

    Args:
        cost:    [B, S, S] non-negative pairwise frame costs (FP32).
        lengths: [B] int64 valid sequence lengths (1 <= L_b <= S).
        gamma:   Soft-min temperature > 0. As gamma -> 0, converges to exact banded hard DTW.
        band:    Half-width W >= 0 of the Sakoe-Chiba band (|i - j| <= W).

    Returns:
        Per-clip Soft-DTW costs of shape [B] divided by L_b.
    """
    if gamma <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    if band < 0:
        raise ValueError(f"band must be >= 0, got {band}")

    c = cost.float()
    bsz, s_len, s_len2 = c.shape
    if s_len != s_len2:
        raise ValueError(f"Expected square [B, S, S] cost matrix, got {tuple(c.shape)}")
    dev = c.device
    inf = float("inf")

    # Anti-diagonal wavefront DP:
    # We index 1-based DP states (i, j) in 1..S with boundary R(0, 0) = 0, R(0, >0) = inf, R(>0, 0) = inf.
    # For anti-diagonal d = i + j in 2..2S, valid i satisfy:
    #   max(1, d - S, ceil((d - band) / 2)) <= i <= min(S, d - 1, floor((d + band) / 2))
    # We keep only the previous two anti-diagonals as dicts mapping i -> tensor[B] or
    # a compact [B, S+1] slice indexed by i! Using [B, S+1] tensors is 100% vectorized on GPU
    # with zero Python inner loops and tiny memory (only 3 rows of size [B, S+1] live at once).
    r_prev2 = torch.full((bsz, s_len + 1), inf, device=dev, dtype=torch.float32)  # d - 2
    r_prev1 = torch.full((bsz, s_len + 1), inf, device=dev, dtype=torch.float32)  # d - 1
    r_prev2[:, 0] = 0.0  # R(0, 0) = 0 on diagonal d = 0

    # Collect R(L, L) whenever diagonal d = 2*L is computed
    diag_vals: list[Tensor] = []

    for d in range(2, 2 * s_len + 1):
        i_lo = max(1, d - s_len, (d - band + 1) // 2)
        i_hi = min(s_len, d - 1, (d + band) // 2)
        if i_lo > i_hi:
            r_cur = torch.full((bsz, s_len + 1), inf, device=dev, dtype=torch.float32)
        else:
            i_idx = torch.arange(i_lo, i_hi + 1, device=dev, dtype=torch.long)
            j_idx = d - i_idx  # in 1..S

            # Predecessors:
            #   diag (i-1, j-1) lives on diagonal d - 2 at index i - 1
            #   up   (i-1, j)   lives on diagonal d - 1 at index i - 1
            #   left (i,   j-1) lives on diagonal d - 1 at index i
            v_diag = r_prev2[:, i_lo - 1 : i_hi]
            v_up = r_prev1[:, i_lo - 1 : i_hi]
            v_left = r_prev1[:, i_lo : i_hi + 1]

            step_cost = c[:, i_idx - 1, j_idx - 1]  # [B, K]
            vals = step_cost + _softmin3(v_diag, v_up, v_left, gamma)

            r_cur = torch.full((bsz, s_len + 1), inf, device=dev, dtype=torch.float32)
            # Use out-of-place scatter/cat to preserve clean autograd graph
            parts = []
            if i_lo > 0:
                parts.append(r_cur[:, :i_lo])
            parts.append(vals)
            if i_hi + 1 <= s_len:
                parts.append(r_cur[:, i_hi + 1 :])
            r_cur = torch.cat(parts, dim=1)

        if d % 2 == 0:
            k = d // 2  # 1..S
            diag_vals.append(r_cur[:, k])
        r_prev2, r_prev1 = r_prev1, r_cur

    diag_mat = torch.stack(diag_vals, dim=1)  # [B, S], entry k-1 is R(k, k)
    len_idx = (lengths.long() - 1).clamp(0, s_len - 1)
    out = diag_mat[torch.arange(bsz, device=dev), len_idx]
    return out / lengths.to(device=dev, dtype=torch.float32).clamp_min(1.0)


def extract_articulated_3d_state(
    joints76: Tensor,
    lhand21: Tensor,
    rhand21: Tensor,
) -> dict[str, Tensor]:
    """Extract exact SOKE-aligned 3D articulated representations from sparse SMPL-X FK outputs.

    Args:
        joints76: [..., 76, 3] (or [..., 144, 3])
        lhand21:  [..., 21, 3]
        rhand21:  [..., 21, 3]

    Returns dict with:
        - ``body``:  [..., 12, 3] upper-body joints relative to pelvis (m)
        - ``lhand``: [..., 21, 3] left hand relative to left wrist (m)
        - ``rhand``: [..., 21, 3] right hand relative to right wrist (m)
        - ``wrist``: [..., 5, 3]  [lw-neck, rw-neck, lw-rw, lw-nose, rw-nose] (m)
        - ``palm``:  [..., 2, 3]  unit palm normals for (left, right)
    """
    ub_idx = list(UPPER_BODY_IDX)
    pelvis = joints76[..., PELVIS_JOINT_IDX : PELVIS_JOINT_IDX + 1, :]
    body = joints76[..., ub_idx, :] - pelvis

    lhand = lhand21 - lhand21[..., HAND_WRIST_IDX : HAND_WRIST_IDX + 1, :]
    rhand = rhand21 - rhand21[..., HAND_WRIST_IDX : HAND_WRIST_IDX + 1, :]

    lw = joints76[..., LWRIST_JOINT_IDX, :]
    rw = joints76[..., RWRIST_JOINT_IDX, :]
    neck = joints76[..., NECK_JOINT_IDX, :]
    nose = joints76[..., NOSE_JOINT_IDX, :]
    wrist = torch.stack([lw - neck, rw - neck, lw - rw, lw - nose, rw - nose], dim=-2)

    def _palm_unit(h: Tensor) -> Tensor:
        n = torch.linalg.cross(
            h[..., HAND_INDEX_MCP_IDX, :] - h[..., HAND_WRIST_IDX, :],
            h[..., HAND_PINKY_MCP_IDX, :] - h[..., HAND_WRIST_IDX, :],
            dim=-1,
        )
        return n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    palm = torch.stack([_palm_unit(lhand21), _palm_unit(rhand21)], dim=-2)
    return {"body": body, "lhand": lhand, "rhand": rhand, "wrist": wrist, "palm": palm}


def _pairwise_joint_l2(a: Tensor, b: Tensor, weights: Tensor | None = None) -> Tensor:
    """Exact differentiable [B, S, S] mean Euclidean joint distance between a, b of shape [B, S, J, 3]."""
    # Compute ||a_i - b_j||_2 safely via expanded diff (J <= 21 so memory is tiny!)
    diff = a.unsqueeze(2) - b.unsqueeze(1)  # [B, S, S, J, 3]
    dist = (diff.square().sum(dim=-1) + 1e-10).sqrt() - 1e-5
    dist = dist.clamp_min(0.0)  # [B, S, S, J]
    if weights is not None:
        w = weights.to(device=a.device, dtype=a.dtype)
        return (dist * w).sum(dim=-1) / w.sum()
    return dist.mean(dim=-1)


def articulated_pairwise_cost(
    pred_state: dict[str, Tensor],
    ref_state: dict[str, Tensor],
    *,
    w_body: float = 0.35,
    w_hand: float = 0.45,
    w_wrist: float = 0.15,
    w_palm: float = 0.05,
    fingertip_boost: float = 1.5,
) -> Tensor:
    """Compute coupled [B, S, S] 3D articulated frame-pair cost matrix in dimensionless units."""
    dev = pred_state["body"].device
    hw = torch.ones(21, device=dev, dtype=torch.float32)
    for idx in FINGERTIP_IDX:
        hw[idx] = float(fingertip_boost)

    c_body = _pairwise_joint_l2(pred_state["body"].float(), ref_state["body"].float()) / 0.10
    c_lh = _pairwise_joint_l2(pred_state["lhand"].float(), ref_state["lhand"].float(), hw) / 0.03
    c_rh = _pairwise_joint_l2(pred_state["rhand"].float(), ref_state["rhand"].float(), hw) / 0.03
    c_hand = 0.5 * (c_lh + c_rh)
    c_wrist = _pairwise_joint_l2(pred_state["wrist"].float(), ref_state["wrist"].float()) / 0.10

    # Palm cosine distance [B, S, S] averaged over left/right
    p_p = pred_state["palm"].float()  # [B, S, 2, 3]
    r_p = ref_state["palm"].float()
    cos_p = torch.einsum("bikc,bjkc->bijk", p_p, r_p).clamp(-1.0, 1.0)
    c_palm = (1.0 - cos_p).mean(dim=-1)

    return (
        float(w_body) * c_body
        + float(w_hand) * c_hand
        + float(w_wrist) * c_wrist
        + float(w_palm) * c_palm
    )


def hand_canonical_frame(hand_rel: Tensor) -> Tensor:
    """Project wrist-centered 21-point hand coordinates into an exact SO(3)-invariant palm frame.

    Uses the rigid metacarpal palm triad (wrist=0, index_mcp=5, pinky_mcp=17) to construct a
    right-handed orthonormal basis (e1, e2, e3). Expressing all 21 hand joints in this basis
    decouples intrinsic finger articulation (handshape / PA-JPE) from global wrist orientation
    with smooth, closed-form gradients (no SVD).
    """
    h = hand_rel.float()
    v1 = h[..., HAND_INDEX_MCP_IDX, :]
    v2 = h[..., HAND_PINKY_MCP_IDX, :]
    e1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    n = torch.linalg.cross(v1, v2, dim=-1)
    e3 = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    e2 = torch.linalg.cross(e3, e1, dim=-1)
    basis = torch.stack([e1, e2, e3], dim=-2)  # [..., 3, 3]
    return torch.einsum("...jc,...kc->...jk", h, basis)


def articulated_soft_dtw_divergence(
    pred_state: dict[str, Tensor],
    gt_state: dict[str, Tensor],
    mask: Tensor,
    *,
    gamma: float = 0.12,
    band: int = 8,
    w_body: float = 0.35,
    w_hand: float = 0.45,
    w_wrist: float = 0.15,
    w_palm: float = 0.05,
    part_dtw_weight: float = 0.35,
    handshape_weight: float = 0.0,
    use_divergence: bool = True,
) -> dict[str, Tensor]:
    """Compute coupled + per-articulator 3D Banded Soft-DTW Divergence + multi-scale kinematics.

    Combines a coupled monotonic path (keeping body, wrists, and hands synchronized) with
    dedicated body-only and hand-only Soft-DTW divergences matching the SOKE articulated protocol,
    plus separate body & hand multi-scale log-speed/acceleration matching so neither articulator
    can cheat DTW via mean shrinkage.
    """
    m = mask.to(torch.bool)
    lengths = m.sum(dim=1).clamp_min(1)

    def _sdtw_pair(c_xy: Tensor, c_xx: Tensor | None, c_yy: Tensor | None) -> Tensor:
        val_xy = banded_soft_dtw(c_xy, lengths, gamma=gamma, band=band)
        if use_divergence and c_xx is not None and c_yy is not None:
            val_xx = banded_soft_dtw(c_xx, lengths, gamma=gamma, band=band)
            val_yy = banded_soft_dtw(c_yy, lengths, gamma=gamma, band=band)
            return (val_xy - 0.5 * (val_xx + val_yy)).clamp_min(0.0).mean()
        return val_xy.mean()

    dev = pred_state["body"].device
    hw = torch.ones(21, device=dev, dtype=torch.float32)
    for idx in FINGERTIP_IDX:
        hw[idx] = 1.5

    # Per-part pairwise distance matrices
    cb_xy = _pairwise_joint_l2(pred_state["body"].float(), gt_state["body"].float()) / 0.10
    ch_xy = 0.5 * (
        _pairwise_joint_l2(pred_state["lhand"].float(), gt_state["lhand"].float(), hw)
        + _pairwise_joint_l2(pred_state["rhand"].float(), gt_state["rhand"].float(), hw)
    ) / 0.03
    cw_xy = _pairwise_joint_l2(pred_state["wrist"].float(), gt_state["wrist"].float()) / 0.10
    cp_xy = (1.0 - torch.einsum("bikc,bjkc->bijk", pred_state["palm"].float(), gt_state["palm"].float()).clamp(-1.0, 1.0)).mean(dim=-1)
    c_xy = float(w_body) * cb_xy + float(w_hand) * ch_xy + float(w_wrist) * cw_xy + float(w_palm) * cp_xy

    if use_divergence:
        cb_xx = _pairwise_joint_l2(pred_state["body"].float(), pred_state["body"].float()) / 0.10
        ch_xx = 0.5 * (
            _pairwise_joint_l2(pred_state["lhand"].float(), pred_state["lhand"].float(), hw)
            + _pairwise_joint_l2(pred_state["rhand"].float(), pred_state["rhand"].float(), hw)
        ) / 0.03
        cw_xx = _pairwise_joint_l2(pred_state["wrist"].float(), pred_state["wrist"].float()) / 0.10
        cp_xx = (1.0 - torch.einsum("bikc,bjkc->bijk", pred_state["palm"].float(), pred_state["palm"].float()).clamp(-1.0, 1.0)).mean(dim=-1)
        c_xx = float(w_body) * cb_xx + float(w_hand) * ch_xx + float(w_wrist) * cw_xx + float(w_palm) * cp_xx
        with torch.no_grad():
            cb_yy = _pairwise_joint_l2(gt_state["body"].float(), gt_state["body"].float()) / 0.10
            ch_yy = 0.5 * (
                _pairwise_joint_l2(gt_state["lhand"].float(), gt_state["lhand"].float(), hw)
                + _pairwise_joint_l2(gt_state["rhand"].float(), gt_state["rhand"].float(), hw)
            ) / 0.03
            cw_yy = _pairwise_joint_l2(gt_state["wrist"].float(), gt_state["wrist"].float()) / 0.10
            cp_yy = (1.0 - torch.einsum("bikc,bjkc->bijk", gt_state["palm"].float(), gt_state["palm"].float()).clamp(-1.0, 1.0)).mean(dim=-1)
            c_yy = float(w_body) * cb_yy + float(w_hand) * ch_yy + float(w_wrist) * cw_yy + float(w_palm) * cp_yy
    else:
        cb_xx = ch_xx = c_xx = cb_yy = ch_yy = c_yy = None

    sdtw_coupled = _sdtw_pair(c_xy, c_xx, c_yy)
    if part_dtw_weight > 0.0:
        sdtw_body = _sdtw_pair(cb_xy, cb_xx, cb_yy)
        sdtw_hand = _sdtw_pair(ch_xy, ch_xx, ch_yy)
        sdtw_loss = (1.0 - float(part_dtw_weight)) * sdtw_coupled + float(part_dtw_weight) * (
            0.45 * sdtw_body + 0.55 * sdtw_hand
        )
    else:
        sdtw_loss = sdtw_coupled

    # Rotation-invariant canonical palm-frame handshape Soft-DTW Divergence (directly targets PA-Hand)
    p_lh_c = hand_canonical_frame(pred_state["lhand"])
    p_rh_c = hand_canonical_frame(pred_state["rhand"])
    g_lh_c = hand_canonical_frame(gt_state["lhand"])
    g_rh_c = hand_canonical_frame(gt_state["rhand"])
    if handshape_weight > 0.0:
        cc_xy = 0.5 * (
            _pairwise_joint_l2(p_lh_c, g_lh_c, hw) + _pairwise_joint_l2(p_rh_c, g_rh_c, hw)
        ) / 0.02
        if use_divergence:
            cc_xx = 0.5 * (
                _pairwise_joint_l2(p_lh_c, p_lh_c, hw) + _pairwise_joint_l2(p_rh_c, p_rh_c, hw)
            ) / 0.02
            with torch.no_grad():
                cc_yy = 0.5 * (
                    _pairwise_joint_l2(g_lh_c, g_lh_c, hw) + _pairwise_joint_l2(g_rh_c, g_rh_c, hw)
                ) / 0.02
        else:
            cc_xx = cc_yy = None
        sdtw_handshape = _sdtw_pair(cc_xy, cc_xx, cc_yy)
        sdtw_loss = sdtw_loss + float(handshape_weight) * sdtw_handshape
    else:
        sdtw_handshape = sdtw_loss.new_zeros(())

    # Multi-scale articulated log-speed and log-accel matching (extra emphasis on hand sharpness!)
    def _part_kinematic_sig(pts: Tensor, scale: float) -> Tensor:
        feats = []
        s_len = pts.shape[1]
        p = pts.float() / scale
        for d in (1, 2, 4):
            if s_len <= d:
                continue
            pair = (m[:, d:] & m[:, :-d]).float()
            denom = pair.sum(dim=1).clamp_min(1.0)
            vel = ((p[:, d:] - p[:, :-d]).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1)
            mean_v = (vel * pair).sum(dim=1) / denom
            feats.append((mean_v + 0.01).log())
        if s_len > 2:
            pair2 = (m[:, 2:] & m[:, 1:-1] & m[:, :-2]).float()
            denom2 = pair2.sum(dim=1).clamp_min(1.0)
            acc_v = p[:, 2:] - 2.0 * p[:, 1:-1] + p[:, :-2]
            acc = (acc_v.square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1)
            mean_a = (acc * pair2).sum(dim=1) / denom2
            feats.append((mean_a + 0.01).log())
        return torch.stack(feats, dim=-1)

    dyn_body = F.smooth_l1_loss(
        _part_kinematic_sig(pred_state["body"], 0.10),
        _part_kinematic_sig(gt_state["body"], 0.10),
        beta=0.1,
    )
    dyn_hand_world = 0.5 * (
        F.smooth_l1_loss(
            _part_kinematic_sig(pred_state["lhand"], 0.03),
            _part_kinematic_sig(gt_state["lhand"], 0.03),
            beta=0.1,
        )
        + F.smooth_l1_loss(
            _part_kinematic_sig(pred_state["rhand"], 0.03),
            _part_kinematic_sig(gt_state["rhand"], 0.03),
            beta=0.1,
        )
    )
    dyn_hand_canon = 0.5 * (
        F.smooth_l1_loss(
            _part_kinematic_sig(p_lh_c, 0.02),
            _part_kinematic_sig(g_lh_c, 0.02),
            beta=0.1,
        )
        + F.smooth_l1_loss(
            _part_kinematic_sig(p_rh_c, 0.02),
            _part_kinematic_sig(g_rh_c, 0.02),
            beta=0.1,
        )
    )
    dyn_hand = 0.65 * dyn_hand_world + 0.35 * dyn_hand_canon
    dyn_loss = 0.35 * dyn_body + 0.65 * dyn_hand

    # Diagonal of c_xy gives aligned framewise 3D error for gentle phase anchoring
    diag = torch.diagonal(c_xy, dim1=1, dim2=2)
    direct_3d = ((diag * m.float()).sum(dim=1) / lengths.float()).mean()

    return {
        "soft_dtw": sdtw_loss,
        "handshape": sdtw_handshape,
        "dynamics": dyn_loss,
        "direct_3d": direct_3d,
    }
