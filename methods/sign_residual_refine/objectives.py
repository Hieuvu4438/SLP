"""Losses of the rollout phase: soft-DTW divergence over the 3D body, and an envelope loss on the size of the movement.

Taken unchanged from methods/chereme_anchor_flow/objectives.py (V23); only what is used here was kept.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .geometry import FINGERTIP_IDX

try:
    from numba import njit as _njit
except ImportError:
    _njit = None


def _softmin3(a: Tensor, b: Tensor, c: Tensor, gamma: float) -> Tensor:
    m = torch.minimum(torch.minimum(a, b), c)
    finite = torch.isfinite(m)
    m_safe = torch.where(finite, m, torch.zeros_like(m))
    inv_g = -1.0 / float(gamma)

    def _se(x: Tensor) -> Tensor:
        ok = torch.isfinite(x) & finite
        xc = torch.where(ok, x, m_safe)
        return torch.where(ok, torch.exp(((xc - m_safe) * inv_g).clamp(-80.0, 0.0)), torch.zeros_like(x))

    s = _se(a) + _se(b) + _se(c)
    out = m_safe - float(gamma) * torch.log(s.clamp_min(1e-30))
    return torch.where(finite, out, torch.full_like(out, float("inf")))


def banded_soft_dtw(cost: Tensor, lengths: Tensor, *, gamma: float = 0.12, band: int = 18) -> Tensor:
    """GPU-vectorized anti-diagonal banded Soft-DTW normalized by sequence length."""
    c = cost.float()
    bsz, sl, _ = c.shape
    dev = c.device
    inf = float("inf")

    r_prev2 = torch.full((bsz, sl + 1), inf, device=dev, dtype=torch.float32)
    r_prev1 = torch.full((bsz, sl + 1), inf, device=dev, dtype=torch.float32)
    r_prev2[:, 0] = 0.0
    diag_vals: list[Tensor] = []

    for d in range(2, 2 * sl + 1):
        i_lo = max(1, d - sl, (d - band + 1) // 2)
        i_hi = min(sl, d - 1, (d + band) // 2)
        if i_lo > i_hi:
            r_cur = torch.full((bsz, sl + 1), inf, device=dev, dtype=torch.float32)
        else:
            i_idx = torch.arange(i_lo, i_hi + 1, device=dev, dtype=torch.long)
            j_idx = d - i_idx
            vals = c[:, i_idx - 1, j_idx - 1] + _softmin3(
                r_prev2[:, i_lo - 1 : i_hi],
                r_prev1[:, i_lo - 1 : i_hi],
                r_prev1[:, i_lo : i_hi + 1],
                gamma,
            )
            r_cur = torch.full((bsz, sl + 1), inf, device=dev, dtype=torch.float32)
            parts = []
            if i_lo > 0:
                parts.append(r_cur[:, :i_lo])
            parts.append(vals)
            if i_hi + 1 <= sl:
                parts.append(r_cur[:, i_hi + 1 :])
            r_cur = torch.cat(parts, dim=1)
        if d % 2 == 0:
            diag_vals.append(r_cur[:, d // 2])
        r_prev2, r_prev1 = r_prev1, r_cur

    diag_mat = torch.stack(diag_vals, dim=1)
    len_idx = (lengths.long() - 1).clamp(0, sl - 1)
    return diag_mat[torch.arange(bsz, device=dev), len_idx] / lengths.to(device=dev, dtype=torch.float32).clamp_min(1.0)


def _pairwise_l2(a: Tensor, b: Tensor, weights: Tensor | None = None) -> Tensor:
    # a, b: [B, S, J, 3] -> [B, S, S]
    diff = a.unsqueeze(2) - b.unsqueeze(1)
    dist = (diff.square().sum(dim=-1) + 1e-10).sqrt() - 1e-5
    dist = dist.clamp_min(0.0)
    if weights is not None:
        w = weights.to(device=a.device, dtype=a.dtype)
        return (dist * w).sum(dim=-1) / w.sum()
    return dist.mean(dim=-1)


def _pairwise_so3_frob(ra: Tensor, rb: Tensor) -> Tensor:
    """Pairwise full 3x3 SO(3) palm frame chordal distance [B, S, S] averaged over L & R hands."""
    # ra, rb: [B, S, 2, 3, 3] -> flatten last 2 dims to 9
    fa = ra.float().reshape(ra.shape[0], ra.shape[1], 2, 9)
    fb = rb.float().reshape(rb.shape[0], rb.shape[1], 2, 9)
    diff = fa.unsqueeze(2) - fb.unsqueeze(1)  # [B, S, S, 2, 9]
    return ((diff.square().sum(dim=-1) + 1e-8).sqrt()).mean(dim=-1)


def _pairwise_vec_l2(a: Tensor, b: Tensor) -> Tensor:
    # a, b: [B, S, D] -> [B, S, S]
    diff = a.float().unsqueeze(2) - b.float().unsqueeze(1)
    return (diff.square().mean(dim=-1) + 1e-8).sqrt()


def _exact_dtw_path_np(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, c = cost.shape
    acc = np.full((r + 1, c + 1), np.inf, dtype=np.float64)
    par = np.zeros((r, c), dtype=np.uint8)
    acc[0, 0] = 0.0
    for i in range(r):
        for j in range(c):
            best = acc[i, j]
            step = 0
            if acc[i, j + 1] < best:
                best = acc[i, j + 1]
                step = 1
            if acc[i + 1, j] < best:
                best = acc[i + 1, j]
                step = 2
            acc[i + 1, j + 1] = cost[i, j] + best
            par[i, j] = step
    pi = np.empty(r + c, dtype=np.int64)
    ti = np.empty(r + c, dtype=np.int64)
    k = 0
    i, j = r - 1, c - 1
    while True:
        pi[k] = i
        ti[k] = j
        k += 1
        if i == 0 and j == 0:
            break
        st = par[i, j]
        if st == 0:
            i -= 1
            j -= 1
        elif st == 1:
            i -= 1
        else:
            j -= 1
    return pi[:k][::-1].copy(), ti[:k][::-1].copy()


_fast_dtw_path = _njit(_exact_dtw_path_np) if _njit is not None else _exact_dtw_path_np


def exact_danskin_dtw(cost: Tensor, lengths: Tensor, *, length_scale_ref: float = 0.0) -> Tensor:
    """Exact unconstrained piecewise-differentiable DTW via Danskin's Envelope Theorem.

    Computes the exact optimal warping path pi* = argmin <pi, C> without Sakoe-Chiba clipping
    or high-gamma Soft-DTW path blurring, and evaluates exact gradients <pi*, dC/dtheta> / L
    (optionally weighted proportionally to sequence length when length_scale_ref > 0).
    """
    c = cost.float()
    bsz = c.shape[0]
    dev = c.device
    c_np = c.detach().cpu().numpy().astype(np.float64, copy=False)
    lens_np = lengths.detach().cpu().numpy().astype(np.int64, copy=False)
    vals: list[Tensor] = []
    for b in range(bsz):
        ln = max(1, int(lens_np[b]))
        pi, ti = _fast_dtw_path(np.ascontiguousarray(c_np[b, :ln, :ln]))
        pi_t = torch.from_numpy(pi).to(device=dev, dtype=torch.long)
        ti_t = torch.from_numpy(ti).to(device=dev, dtype=torch.long)
        v = c[b, pi_t, ti_t].sum() / float(ln)
        if length_scale_ref > 0.0:
            v = v * min(2.5, max(0.5, float(ln) / float(length_scale_ref)))
        vals.append(v)
    return torch.stack(vals).mean()


def chereme_bound_soft_dtw_divergence(
    pred_st: dict[str, Tensor],
    gt_st: dict[str, Tensor],
    mask: Tensor,
    *,
    gamma: float = 0.12,
    band: int = 18,
    hold_boost: float = 0.45,
    part_aux_weight: float = 0.30,
    body_aux_share: float = 0.50,
    finger_aux_share: float = 0.0,
    body_coupled_boost: float = 1.0,
    idle_arm_weight: float = 0.0,
    exact_dtw_weight: float = 0.0,
    length_scale_ref: float = 0.0,
) -> dict[str, Tensor]:
    """Single-Path Chereme-Bound Soft-DTW Divergence + Hold-Nucleus Salience + Full-SO(3) Palm + Face + Idle-Arm Anchor.

    Synchronizes Body, 7 Body-Landmarks, Full 3x3 SO(3) Palm Orientation, Canonical Finger Handshape,
    Facial Expression/Jaw, and Hand Activity on ONE shared warping path so articulators MUST bind on
    the exact same frame, especially at lexical Hold Nuclei!
    """
    m = mask.to(torch.bool)
    lengths = m.sum(dim=1).clamp_min(1)
    dev = pred_st["body"].device

    hw = torch.ones(21, device=dev, dtype=torch.float32)
    for idx in FINGERTIP_IDX:
        hw[idx] = 1.5

    wb_c = 0.22 * float(body_coupled_boost)
    wl_c = 0.18 * float(body_coupled_boost)
    w_rest = 0.22 + 0.14 + 0.14 + 0.06 + 0.04
    w_tot = wb_c + wl_c + w_rest

    def _pair_mats(a: dict[str, Tensor], b: dict[str, Tensor]):
        cb = _pairwise_l2(a["body"].float(), b["body"].float()) / 0.10
        ca_arm = _pairwise_l2(a["arm_chain"].float(), b["arm_chain"].float()) / 0.09 if "arm_chain" in a and "arm_chain" in b else cb
        cl = _pairwise_l2(a["landmarks"].float(), b["landmarks"].float()) / 0.10
        cp = _pairwise_so3_frob(a["palm_rot"], b["palm_rot"]) / 0.50
        ch_w = 0.5 * (_pairwise_l2(a["lhand"].float(), b["lhand"].float(), hw) + _pairwise_l2(a["rhand"].float(), b["rhand"].float(), hw)) / 0.03
        ch_c = 0.5 * (_pairwise_l2(a["lhand_c"].float(), b["lhand_c"].float(), hw) + _pairwise_l2(a["rhand_c"].float(), b["rhand_c"].float(), hw)) / 0.022
        if "finger_geo" in a and "finger_geo" in b:
            cf_geo = _pairwise_vec_l2(a["finger_geo"].flatten(-2), b["finger_geo"].flatten(-2)) / 0.018
            ch_loc = 0.55 * ch_c + 0.45 * cf_geo
        else:
            ch_loc = ch_c
        cf = _pairwise_vec_l2(a["face"], b["face"]) / 1.0
        ca = _pairwise_vec_l2(a["activity"], b["activity"]) / 0.35
        cb_chain = 0.85 * cb + 0.15 * ca_arm
        coupled = (wb_c * cb_chain + wl_c * cl + 0.22 * cp + 0.14 * ch_w + 0.14 * ch_loc + 0.06 * cf + 0.04 * ca) / w_tot
        return coupled, cb_chain, ch_w, ch_loc

    c_xy, cb_xy, ch_xy, cf_xy = _pair_mats(pred_st, gt_st)
    c_xx, cb_xx, ch_xx, cf_xx = _pair_mats(pred_st, pred_st)
    with torch.no_grad():
        c_yy, cb_yy, ch_yy, cf_yy = _pair_mats(gt_st, gt_st)

    # Physical Resting-Arm Gravity Calibration: detect resting hands directly via vertical wrist drop
    # below neck (landmarks[..., 2/3, 1] = wrist_y - neck_y < -0.34m, immune to 4mm GT jitter!),
    # and combine elbow+wrist proximity with an asymmetric upward-float hinge on resting frames!
    if idle_arm_weight > 0.0:
        lw_y_g = gt_st["landmarks"][..., 2, 1].float()  # [B, S]
        rw_y_g = gt_st["landmarks"][..., 3, 1].float()
        lw_y_p = pred_st["landmarks"][..., 2, 1].float()
        rw_y_p = pred_st["landmarks"][..., 3, 1].float()
        idle_l = torch.sigmoid((-0.34 - lw_y_g) / 0.03)  # ~1 when GT L-wrist rests below -34cm
        idle_r = torch.sigmoid((-0.34 - rw_y_g) / 0.03)
        el_l = _pairwise_l2(pred_st["body"][..., [3, 5], :].float(), gt_st["body"][..., [3, 5], :].float()) / 0.10
        el_r = _pairwise_l2(pred_st["body"][..., [4, 6], :].float(), gt_st["body"][..., [4, 6], :].float()) / 0.10
        lift_l = F.relu(lw_y_p.unsqueeze(2) - lw_y_g.unsqueeze(1) - 0.02) / 0.10
        lift_r = F.relu(rw_y_p.unsqueeze(2) - rw_y_g.unsqueeze(1) - 0.02) / 0.10
        c_idle = (el_l + 1.5 * lift_l) * idle_l.unsqueeze(1) + (el_r + 1.5 * lift_r) * idle_r.unsqueeze(1)
        c_xy = c_xy + float(idle_arm_weight) * c_idle
        cb_xy = cb_xy + float(idle_arm_weight) * c_idle

    # Apply gentle Hold-Nucleus salience weighting to the target column of c_xy (mean-normalized per clip!)
    if hold_boost > 0.0:
        hs = gt_st["hold_sal"].float()  # [B, S]
        w_hold = 1.0 + float(hold_boost) * hs
        w_mean = ((w_hold * m.float()).sum(dim=1, keepdim=True) / lengths.float().unsqueeze(1)).clamp_min(1e-4)
        w_norm = (w_hold / w_mean).unsqueeze(1)  # [B, 1, S]
        c_xy_w = c_xy * w_norm
        with torch.no_grad():
            c_yy_w = c_yy * w_norm
    else:
        c_xy_w, c_yy_w = c_xy, c_yy

    eff_band = max(int(band), (int(pred_st["body"].shape[1]) + 3) // 4)
    ew = float(exact_dtw_weight)
    lref = float(length_scale_ref)
    len_w = (lengths.to(device=dev, dtype=torch.float32) / lref).clamp(0.5, 2.5) if lref > 0.0 else None

    # One recursion over all cost matrices: same values as separate calls, about 10x fewer kernels
    mats = [c_xy_w, c_xx, c_yy_w]
    if part_aux_weight > 0.0:
        mats += [cb_xy, cb_xx, cb_yy, ch_xy, ch_xx, ch_yy]
        if float(finger_aux_share) > 0.0:
            mats += [cf_xy, cf_xx, cf_yy]
    sd_all = iter(banded_soft_dtw(torch.cat([q.float() for q in mats]), lengths.repeat(len(mats)), gamma=gamma, band=eff_band).chunk(len(mats)))

    def _div(xy: Tensor) -> Tensor:
        d_xy, d_xx, d_yy = next(sd_all), next(sd_all), next(sd_all)
        sd_vec = (d_xy - 0.5 * (d_xx + d_yy)).clamp_min(0.0)
        sd = (sd_vec * len_w).mean() if len_w is not None else sd_vec.mean()
        if ew > 0.0:
            return (1.0 - ew) * sd + ew * exact_danskin_dtw(xy, lengths, length_scale_ref=lref)
        return sd

    sdtw_coupled = _div(c_xy_w)
    if part_aux_weight > 0.0:
        sdtw_body = _div(cb_xy)
        sdtw_hand = _div(ch_xy)
        fs = float(finger_aux_share)
        bs = float(body_aux_share)
        hand_rem = max(0.0, 1.0 - bs)
        if fs > 0.0:
            sdtw_fin = _div(cf_xy)
            # finger_aux_share splits ONLY the hand share (never steals from body_aux_share!)
            f_w = min(hand_rem, fs)
            hs_w = max(0.0, hand_rem - f_w)
            part_mix = bs * sdtw_body + hs_w * sdtw_hand + f_w * sdtw_fin
        else:
            part_mix = bs * sdtw_body + hand_rem * sdtw_hand
        sdtw_total = (1.0 - float(part_aux_weight)) * sdtw_coupled + float(part_aux_weight) * part_mix
    else:
        sdtw_total = sdtw_coupled

    # Multi-scale articulated log-speed/accel matching (body + world-hand + canonical-hand + palm SO(3)!)
    def _kin_sig(pts: Tensor, scale_v: float) -> Tensor:
        feats = []
        sl = pts.shape[1]
        p = pts.float().reshape(pts.shape[0], sl, -1) / scale_v
        for d in (1, 2, 4):
            if sl <= d:
                continue
            pm = (m[:, d:] & m[:, :-d]).float()
            vel = ((p[:, d:] - p[:, :-d]).square().mean(dim=-1) + 1e-10).sqrt()
            feats.append(((vel * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0) + 0.01).log())
        if sl > 2:
            pm2 = (m[:, 2:] & m[:, 1:-1] & m[:, :-2]).float()
            acc = ((p[:, 2:] - 2.0 * p[:, 1:-1] + p[:, :-2]).square().mean(dim=-1) + 1e-10).sqrt()
            feats.append(((acc * pm2).sum(dim=1) / pm2.sum(dim=1).clamp_min(1.0) + 0.01).log())
        return torch.stack(feats, dim=-1)

    dyn = (
        0.25 * F.smooth_l1_loss(_kin_sig(pred_st["body"], 0.10), _kin_sig(gt_st["body"], 0.10), beta=0.1)
        + 0.25 * F.smooth_l1_loss(_kin_sig(pred_st["palm_rot"], 0.50), _kin_sig(gt_st["palm_rot"], 0.50), beta=0.1)
        + 0.25 * 0.5 * (
            F.smooth_l1_loss(_kin_sig(pred_st["lhand"], 0.03), _kin_sig(gt_st["lhand"], 0.03), beta=0.1)
            + F.smooth_l1_loss(_kin_sig(pred_st["rhand"], 0.03), _kin_sig(gt_st["rhand"], 0.03), beta=0.1)
        )
        + 0.25 * 0.5 * (
            F.smooth_l1_loss(_kin_sig(pred_st["lhand_c"], 0.02), _kin_sig(gt_st["lhand_c"], 0.02), beta=0.1)
            + F.smooth_l1_loss(_kin_sig(pred_st["rhand_c"], 0.02), _kin_sig(gt_st["rhand_c"], 0.02), beta=0.1)
        )
    )
    return {"soft_dtw": sdtw_total, "coupled": sdtw_coupled, "dynamics": dyn}


def _temporal_std_flat(x: Tensor, mask: Tensor, eps: float = 1e-4) -> Tensor:
    m = mask.to(torch.bool)
    mf = m.float()
    den = mf.sum(dim=1).clamp_min(1.0)
    f = x.float().reshape(x.shape[0], x.shape[1], -1)
    mu = (f * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / den[:, None, None]
    sq = (f - mu).square().mean(dim=-1)
    return ((sq * mf).sum(dim=1) / den + eps * eps).sqrt()


def _peak90_flat(x: Tensor, mask: Tensor, eps: float = 1e-4) -> Tensor:
    m = mask.to(torch.bool)
    mf = m.float()
    den = mf.sum(dim=1).clamp_min(1.0)
    f = x.float().reshape(x.shape[0], x.shape[1], -1)
    mu = (f * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / den[:, None, None]
    rad = ((f - mu).square().mean(dim=-1) + eps * eps).sqrt()
    peaks = []
    for i in range(f.shape[0]):
        n = int(m[i].sum().item())
        peaks.append(rad[i, 0] if n <= 1 else torch.quantile(rad[i, :n], 0.90))
    return torch.stack(peaks, dim=0)


def _asym_log_ratio(pr: Tensor, gt: Tensor, *, under_w: float = 0.65, eps: float = 1e-3) -> Tensor:
    lr = torch.log((pr.float() + eps) / (gt.float() + eps))
    return F.smooth_l1_loss(lr, torch.zeros_like(lr), beta=0.15) + float(under_w) * F.relu(-lr).square().mean()


def full_orientation_envelope_loss(
    pred_st: dict[str, Tensor],
    gt_st: dict[str, Tensor],
    mask: Tensor,
    *,
    under_weight: float = 0.65,
) -> dict[str, Tensor]:
    """Anti-regression-to-mean envelope explicitly including World-Frame Hand & Full SO(3) Palm Orientation!"""
    m = mask.to(torch.bool)
    p_hw = torch.cat([pred_st["lhand"], pred_st["rhand"]], dim=-2)
    g_hw = torch.cat([gt_st["lhand"], gt_st["rhand"]], dim=-2)
    p_hc = torch.cat([pred_st["lhand_c"], pred_st["rhand_c"]], dim=-2)
    g_hc = torch.cat([gt_st["lhand_c"], gt_st["rhand_c"]], dim=-2)

    p_head = pred_st["body"][..., 7:12, :] - pred_st["body"][..., 0:1, :]
    g_head = gt_st["body"][..., 7:12, :] - gt_st["body"][..., 0:1, :]

    pairs = [
        (0.18, pred_st["body"], gt_st["body"]),
        (0.04, p_head, g_head),                          # Preserves natural head tilt NMMs without inflating 5-head-keypoint JPE!
        (0.21, pred_st["landmarks"], gt_st["landmarks"]),
        (0.21, p_hw, g_hw),                              # Cures 0.43x amp_ratio_hand collapse!
        (0.14, pred_st["palm_rot"], gt_st["palm_rot"]),  # Explicit 3x3 SO(3) orientation dispersion!
        (0.11, p_hc, g_hc),
        (0.11, pred_st["finger_geo"], gt_st["finger_geo"]) if "finger_geo" in pred_st and "finger_geo" in gt_st else (0.11, p_hc, g_hc),
    ]
    l_std = sum(w * _asym_log_ratio(_temporal_std_flat(p, m), _temporal_std_flat(g, m), under_w=under_weight) for w, p, g in pairs)
    l_pk = sum(w * _asym_log_ratio(_peak90_flat(p, m), _peak90_flat(g, m), under_w=under_weight) for w, p, g in pairs)
    with torch.no_grad():
        amp_w = (_temporal_std_flat(pred_st["landmarks"], m) / _temporal_std_flat(gt_st["landmarks"], m).clamp_min(1e-3)).mean()
        amp_hw = (_temporal_std_flat(p_hw, m) / _temporal_std_flat(g_hw, m).clamp_min(1e-3)).mean()
    return {"total": 0.55 * l_std + 0.45 * l_pk, "amp_wrist": amp_w, "amp_hand_world": amp_hw}
