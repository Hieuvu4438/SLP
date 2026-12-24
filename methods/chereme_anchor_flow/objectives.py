"""First-principles objectives for CAF-Sign:
  1. Stage-1 6D-SO(3) + Matrix-Direct 3D FK + Landmark + Palm-SO(3) + Activity Codec Loss
  2. Stage-3 Continuous Anchor-GET (CA-GET) STE-Free Encoder Co-Evolution
  3. Stage-4 Single-Path Chereme-Bound Soft-DTW Divergence with Hold-Nucleus Salience & Face
  4. Full-SO(3) Orientation-Aware Anti-Collapse Kinematic Envelope & M=2 Energy-Score Repulsion
  5. Train-Only Fine-Grained Cross-Modal Contrastive Sign Reader (ZERO SiCLIP leakage!)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from numba import njit as _njit
except ImportError:
    _njit = None

from .codec import KinemaCheremeCodec, LatentStandardizer, RoPETransformerBlock, zero_pad
from .flow_llm import CheremeAnchorFlowLLM, sample_smooth_gp_noise, token_scale_ids
from .geometry import (
    FINGERTIP_IDX,
    KinemaSMPLX,
    compute_smcc_anchor_salience,
    extract_chereme_state,
    matrix_to_rot6d,
)


# ---------------------------------------------------------------------------
# 1. Stage-1 KinemaCheremeCodec Loss
# ---------------------------------------------------------------------------


def compute_codec_loss(
    codec: KinemaCheremeCodec,
    x_norm: Tensor,
    frame_mask: Tensor,
    fk: KinemaSMPLX,
    *,
    latent_noise_std: float = 0.03,
    latent_noise_prob: float = 0.25,
    fk_subsample: int = 2,
) -> dict[str, Tensor]:
    """Full 6D-SO(3) geodesic + matrix-direct 3D FK + landmark + palm-SO(3) + activity codec loss."""
    m = frame_mask.to(torch.bool)
    mf = m.float()
    z, tm, meta = codec.encode(x_norm, m, fk)

    z_dec = z
    if codec.training and latent_noise_std > 0.0 and latent_noise_prob > 0.0:
        pick = torch.rand((z.shape[0], 1, 1), device=z.device) < float(latent_noise_prob)
        z_std = z.detach().float().std(dim=(0, 1), keepdim=True).clamp_min(0.1)
        z_dec = zero_pad(torch.where(pick, z + torch.randn_like(z) * (float(latent_noise_std) * z_std), z), tm)

    dec = codec.decode(z_dec, tm, fk)

    gt_rot41 = meta["rot41"].float()        # [B, T, 41, 3, 3]
    pr_rot41 = dec.rot41.float()            # [B, T, 41, 3, 3]
    gt_expr = meta["expr"].float()          # [B, T, 10]
    gt_st = meta["state"]

    # Joint weights: boost L_Wrist (8) & R_Wrist (9) by 2.2x, elbows (6,7) by 1.5x, hands (10..39) by 1.3x
    jw = torch.ones(41, device=x_norm.device, dtype=torch.float32)
    jw[6:8] = 1.5
    jw[8:10] = 2.2
    jw[10:40] = 1.3
    jw = jw / jw.mean()

    # Exact SO(3) chordal/Frobenius geodesic error ||R_hat - R||_F (smooth everywhere!)
    r_diff_sq = (pr_rot41 - gt_rot41).square().sum(dim=(-1, -2))  # [B, T, 41]
    r_dist = (r_diff_sq + 1e-8).sqrt()
    den_f = mf.sum(dim=1).clamp_min(1.0)
    l_geo = (((r_dist * jw).mean(dim=-1) * mf).sum(dim=1) / den_f).mean()

    # Velocity consistency on rotation matrices & expr
    if x_norm.shape[1] > 1:
        pm = (m[:, 1:] & m[:, :-1]).float()
        den_v = pm.sum(dim=1).clamp_min(1.0)
        dr_pr = pr_rot41[:, 1:] - pr_rot41[:, :-1]
        dr_gt = gt_rot41[:, 1:] - gt_rot41[:, :-1]
        dv = ((dr_pr - dr_gt).square().sum(dim=(-1, -2)) + 1e-8).sqrt()
        l_vel_r = (((dv * jw).mean(dim=-1) * pm).sum(dim=1) / den_v).mean()
        de = F.smooth_l1_loss(dec.expr[:, 1:] - dec.expr[:, :-1], gt_expr[:, 1:] - gt_expr[:, :-1], beta=0.05, reduction="none").mean(dim=-1)
        l_vel_e = ((de * pm).sum(dim=1) / den_v).mean()
        l_vel = l_vel_r + 0.25 * l_vel_e
    else:
        l_vel = l_geo.new_zeros(())

    # Direct 133-D normalized SOKE anchor + facial expression
    e133 = F.smooth_l1_loss(dec.pose_133.float(), x_norm.float(), beta=0.1, reduction="none").mean(dim=-1)
    l_133 = ((e133 * mf).sum(dim=1) / den_f).mean()
    l_expr = ((F.smooth_l1_loss(dec.expr.float(), gt_expr, beta=0.1, reduction="none").mean(dim=-1) * mf).sum(dim=1) / den_f).mean()

    # Hand-activity gate BCE
    bce = F.binary_cross_entropy_with_logits(dec.act_logits.float(), gt_st["activity"].float(), reduction="none").mean(dim=-1)
    l_act = ((bce * mf).sum(dim=1) / den_f).mean()

    # Exact Matrix-Direct 3D SMPL-X FK + Palm SO(3) + Body-Landmark + Canonical Handshape loss
    step = max(1, int(fk_subsample))
    pr_r_s = pr_rot41[:, 0::step]
    pr_e_s = dec.expr.float()[:, 0::step]
    m_s = m[:, 0::step]
    mf_s = m_s.float()
    den_s = mf_s.sum(dim=1).clamp_min(1.0)
    bsz, sl = pr_r_s.shape[:2]

    j76, lh21, rh21 = fk.forward_from_rotmats(pr_r_s.reshape(-1, 41, 3, 3), pr_e_s.reshape(-1, 10), chunk=2048)
    pr_st = extract_chereme_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3), frame_mask=m_s)

    def _l2_3d(a: Tensor, b: Tensor, sc: float) -> Tensor:
        d = ((a.float() - b.float()).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
        return ((d * mf_s).sum(dim=1) / den_s).mean()

    l_body = _l2_3d(pr_st["body"], gt_st["body"][:, 0::step], 0.10)
    l_arm = _l2_3d(pr_st["arm_chain"], gt_st["arm_chain"][:, 0::step], 0.08)
    l_lh = _l2_3d(pr_st["lhand"], gt_st["lhand"][:, 0::step], 0.03)
    l_rh = _l2_3d(pr_st["rhand"], gt_st["rhand"][:, 0::step], 0.03)
    l_hc = 0.5 * (
        _l2_3d(pr_st["lhand_c"], gt_st["lhand_c"][:, 0::step], 0.025)
        + _l2_3d(pr_st["rhand_c"], gt_st["rhand_c"][:, 0::step], 0.025)
    )
    fg_d = ((pr_st["finger_geo"].float() - gt_st["finger_geo"][:, 0::step].float()).abs().mean(dim=(-1, -2))) / 0.015
    l_fgeo = ((fg_d * mf_s).sum(dim=1) / den_s).mean()
    l_land = _l2_3d(pr_st["landmarks"], gt_st["landmarks"][:, 0::step], 0.10)
    # Full 3x3 SO(3) palm frame error
    dp = ((pr_st["palm_rot"] - gt_st["palm_rot"][:, 0::step]).square().sum(dim=(-1, -2)) + 1e-8).sqrt().mean(dim=-1) / 0.50
    l_palm = ((dp * mf_s).sum(dim=1) / den_s).mean()

    l_fk = 0.20 * l_body + 0.14 * l_arm + 0.20 * (0.5 * (l_lh + l_rh)) + 0.15 * l_hc + 0.11 * l_fgeo + 0.10 * l_land + 0.10 * l_palm

    total = l_geo + 0.50 * l_vel + 0.30 * l_133 + 0.20 * l_expr + 0.85 * l_fk + 0.12 * l_act
    return {
        "total": total,
        "geo": l_geo,
        "fk": l_fk,
        "palm": l_palm,
        "land": l_land,
        "act": l_act,
        "z": z,
        "tm": tm,
    }


# ---------------------------------------------------------------------------
# 2. Stage-3 Continuous Anchor-GET (CA-GET) End-to-End Co-Evolution
# ---------------------------------------------------------------------------


def continuous_anchor_get_loss(
    codec: KinemaCheremeCodec,
    scale: LatentStandardizer,
    frozen_llm: CheremeAnchorFlowLLM,
    fk: KinemaSMPLX,
    x_norm: Tensor,
    frame_mask: Tensor,
    text_ids: Tensor,
    text_mask: Tensor,
    lang_ids: Tensor,
    z_ref_raw: Tensor,
    *,
    get_weight: float = 0.35,
    drift_weight: float = 0.12,
) -> dict[str, Tensor]:
    """STE-free, Jensen-gap-free Continuous Anchor-GET co-evolving ONLY codec.encoder E_phi.

    frozen_llm and codec.decoder have requires_grad=False while preserving full input gradients!
    Clean continuous anchor latents z_phi at anchor positions (m%4==0 or m%2==0) flow through
    frozen 28-layer Qwen3-0.6B -> predicted non-anchor latents -> frozen decoder -> exact 3D FK!
    """
    m = frame_mask.to(torch.bool)
    z_raw, tm, meta = codec.encode(x_norm, m, fk)
    z_std = scale(z_raw, tm)
    bsz, m_len, dim = z_std.shape
    dev = z_std.device
    tmf = tm.float()

    # 1. Exact reconstruction anchor through strictly frozen decoder (prevents any collapse!)
    dec_rec = codec.decode(z_raw, tm, fk)
    gt_rot41 = meta["rot41"].float()
    gt_st = meta["state"]
    mf = m.float()
    den_f = mf.sum(dim=1).clamp_min(1.0)
    l_rec_geo = (((dec_rec.rot41.float() - gt_rot41).square().sum(dim=(-1, -2)) + 1e-8).sqrt().mean(dim=-1) * mf).sum(dim=1) / den_f
    l_rec_133 = (F.smooth_l1_loss(dec_rec.pose_133.float(), x_norm.float(), beta=0.1, reduction="none").mean(dim=-1) * mf).sum(dim=1) / den_f
    l_rec = l_rec_geo.mean() + 0.35 * l_rec_133.mean()

    # 2. Continuous Anchor-GET forward through frozen 28-layer Qwen3-0.6B + frozen decoder
    sal_gt = None
    td_ref = None
    ht_ref = None
    if getattr(frozen_llm, "use_adaptive_anchors", False):
        sal_gt = compute_smcc_anchor_salience(gt_st, m, pool_stride=codec.stride)[:, :m_len]
        is_anchor = (sal_gt >= 0.55) & tm
        with torch.no_grad():
            d_ref = frozen_llm.predict_duration(text_ids, text_mask, lang_ids)
            td_ref = d_ref["tok_dur"].detach()
            ht_ref = d_ref["h_text"].detach()
    else:
        scales = token_scale_ids(m_len, dev)
        use_half = (torch.rand((bsz, 1), device=dev) < 0.5)
        is_anchor = torch.where(use_half, (scales <= 1).unsqueeze(0), (scales == 0).unsqueeze(0)) & tm
    is_pred = tm & (~is_anchor)

    eps = sample_smooth_gp_noise((bsz, m_len, dim), device=dev, ell=frozen_llm.gp_ell)
    # Clean encoder latents z_std at anchor positions (GRADIENTS ACTIVE!), GP noise at masked positions
    y_in = torch.where(is_anchor.unsqueeze(-1), z_std, eps) * tmf.unsqueeze(-1)
    t_in = torch.where(is_anchor, torch.ones((bsz, m_len), device=dev), torch.zeros((bsz, m_len), device=dev))

    x1_pred_std = frozen_llm.forward_flow(text_ids, text_mask, lang_ids, y_in, t_in, tm, tok_dur=td_ref, sal_prob=sal_gt, h_text=ht_ref)["x1_hat"]
    # Combine predicted non-anchors (grad flows through frozen LLM back to z_std at anchors!) with detached anchors
    u_std = torch.where(is_pred.unsqueeze(-1), x1_pred_std, z_std.detach()) * tmf.unsqueeze(-1)
    u_raw = scale.inverse(u_std, tm)

    dec_gen = codec.decode(u_raw, tm, fk)
    # Exact 3D SMPL-X FK generated-motion loss on stride-2 subsampled frames
    pr_r_s = dec_gen.rot41.float()[:, 0::2]
    pr_e_s = dec_gen.expr.float()[:, 0::2]
    m_s = m[:, 0::2]
    mf_s = m_s.float()
    den_s = mf_s.sum(dim=1).clamp_min(1.0)
    sl = pr_r_s.shape[1]
    j76, lh21, rh21 = fk.forward_from_rotmats(pr_r_s.reshape(-1, 41, 3, 3), pr_e_s.reshape(-1, 10), chunk=2048)
    pr_st = extract_chereme_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3), frame_mask=m_s)

    def _e3(a: Tensor, b: Tensor, sc: float) -> Tensor:
        d = ((a.float() - b.float()).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
        return ((d * mf_s).sum(dim=1) / den_s).mean()

    dp = ((pr_st["palm_rot"] - gt_st["palm_rot"][:, 0::2]).square().sum(dim=(-1, -2)) + 1e-8).sqrt().mean(dim=-1) / 0.50
    fg_d = (pr_st["finger_geo"].float() - gt_st["finger_geo"][:, 0::2].float()).abs().mean(dim=(-1, -2)) / 0.015
    l_get_3d = (
        0.22 * _e3(pr_st["body"], gt_st["body"][:, 0::2], 0.10)
        + 0.14 * _e3(pr_st["arm_chain"], gt_st["arm_chain"][:, 0::2], 0.09)
        + 0.18 * _e3(pr_st["landmarks"], gt_st["landmarks"][:, 0::2], 0.10)
        + 0.20 * ((dp * mf_s).sum(dim=1) / den_s).mean()
        + 0.16 * 0.5 * (
            _e3(pr_st["lhand_c"], gt_st["lhand_c"][:, 0::2], 0.025)
            + _e3(pr_st["rhand_c"], gt_st["rhand_c"][:, 0::2], 0.025)
        )
        + 0.10 * ((fg_d * mf_s).sum(dim=1) / den_s).mean()
    )

    # 3. Soft latent-support drift anchor against initial encoder E_0
    l_drift = (((z_raw.float() - z_ref_raw.detach().float()).square().mean(dim=-1) * tmf).sum(dim=1) / tmf.sum(dim=1).clamp_min(1.0)).mean()

    total = l_rec + float(get_weight) * l_get_3d + float(drift_weight) * l_drift
    return {"total": total, "rec": l_rec, "get_3d": l_get_3d, "drift": l_drift}


# ---------------------------------------------------------------------------
# 3. Single-Path Chereme-Bound Soft-DTW Divergence + Hold-Nucleus Salience
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Full-SO(3) Orientation-Aware Anti-Collapse Envelope & Energy-Score Repulsion
# ---------------------------------------------------------------------------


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


def _lowpass3(x: Tensor, mask: Tensor) -> Tensor:
    bsz, sl = x.shape[:2]
    if sl <= 2:
        return x
    mf = mask.float()[:, :, None]
    flat = x.float().reshape(bsz, sl, -1) * mf
    k = flat.new_tensor([0.25, 0.50, 0.25]).view(1, 1, 3)
    num = F.conv1d(F.pad(flat.transpose(1, 2), (1, 1), mode="replicate"), k.expand(flat.shape[-1], 1, 3), groups=flat.shape[-1])
    den = F.conv1d(F.pad(mf.transpose(1, 2), (1, 1), mode="replicate"), k).clamp_min(1e-4)
    return (num / den).transpose(1, 2).reshape_as(x)


def full_orientation_energy_score_loss(
    st_a: dict[str, Tensor],
    st_b: dict[str, Tensor],
    gt_st: dict[str, Tensor],
    mask: Tensor,
    *,
    beta: float = 0.18,
    cap_ratio: float = 0.65,
) -> dict[str, Tensor]:
    """Strictly Proper M=2 Energy-Score repulsion covering Body + Landmarks + World Hands + Palm SO(3) + Canon Hands."""
    m = mask.to(torch.bool)
    mf = m.float()
    den = mf.sum(dim=1).clamp_min(1.0)

    def _pdist(a: Tensor, b: Tensor, g: Tensor, floor: float) -> Tensor:
        al = _lowpass3(a, m).reshape(a.shape[0], a.shape[1], -1)
        bl = _lowpass3(b, m).reshape(b.shape[0], b.shape[1], -1)
        df = ((al - bl).square().mean(dim=-1) + 1e-8).sqrt()
        dc = (df * mf).sum(dim=1) / den
        sg = _temporal_std_flat(g, m).detach().clamp_min(floor)
        return dc / sg

    a_hw = torch.cat([st_a["lhand"], st_a["rhand"]], dim=-2)
    b_hw = torch.cat([st_b["lhand"], st_b["rhand"]], dim=-2)
    g_hw = torch.cat([gt_st["lhand"], gt_st["rhand"]], dim=-2)
    a_hc = torch.cat([st_a["lhand_c"], st_a["rhand_c"]], dim=-2)
    b_hc = torch.cat([st_b["lhand_c"], st_b["rhand_c"]], dim=-2)
    g_hc = torch.cat([gt_st["lhand_c"], gt_st["rhand_c"]], dim=-2)

    d_norm = (
        0.22 * _pdist(st_a["body"], st_b["body"], gt_st["body"], 0.01)
        + 0.24 * _pdist(st_a["landmarks"], st_b["landmarks"], gt_st["landmarks"], 0.015)
        + 0.22 * _pdist(a_hw, b_hw, g_hw, 0.005)
        + 0.16 * _pdist(st_a["palm_rot"], st_b["palm_rot"], gt_st["palm_rot"], 0.05)
        + 0.16 * _pdist(a_hc, b_hc, g_hc, 0.004)
    )
    cap = float(cap_ratio)
    capped = cap * torch.tanh(d_norm / max(cap, 1e-4))
    return {"loss": -0.5 * float(beta) * capped.mean(), "pair_dist": d_norm.mean().detach()}


def salience_pgl_loss(sal_logits: Tensor, sal_gt: Tensor, tok_mask: Tensor) -> Tensor:
    """FVS-inspired Prior-Guided Loss for Content-Adaptive Anchor Salience (BCE + Temporal Continuity + Per-Clip Ranking)."""
    m = tok_mask.to(torch.bool)
    mf = m.float()
    bce = F.binary_cross_entropy_with_logits(sal_logits.float(), sal_gt.float().clamp(0.0, 1.0), reduction="none")
    l_bce = (bce * mf).sum() / mf.sum().clamp_min(1.0)
    if sal_logits.shape[1] > 1:
        p = torch.sigmoid(sal_logits.float())
        pm = (m[:, 1:] & m[:, :-1]).float()
        # Suppress fragmented anchor flicker while allowing sharp transitions where GT changes
        smooth_w = (1.0 - (sal_gt[:, 1:].float() - sal_gt[:, :-1].float()).abs()).clamp(0.0, 1.0) * pm
        l_temp = ((p[:, 1:] - p[:, :-1]).abs() * smooth_w).sum() / smooth_w.sum().clamp_min(1.0)
    else:
        l_temp = l_bce.new_zeros(())
    # Per-clip Pearson correlation alignment directly optimizes relative anchor ranking (matches z-scored inference!)
    den = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
    l_mu = (sal_logits.float() * mf).sum(dim=1, keepdim=True) / den
    g_mu = (sal_gt.float() * mf).sum(dim=1, keepdim=True) / den
    ld = (sal_logits.float() - l_mu) * mf
    gd = (sal_gt.float() - g_mu) * mf
    corr = (ld * gd).sum(dim=1) / ((ld.square().sum(dim=1) + 1e-6).sqrt() * (gd.square().sum(dim=1) + 1e-6).sqrt())
    l_corr = (1.0 - corr).mean()
    return l_bce + 0.25 * l_temp + 0.35 * l_corr


# ---------------------------------------------------------------------------
# 5. Train-Only Fine-Grained Contrastive Sign Reader (ZERO SiCLIP Leakage!)
# ---------------------------------------------------------------------------


def extract_reader_3d_features(st: dict[str, Tensor]) -> Tensor:
    """Compact 3D chereme feature vector [B, S, 118] for train-only fine-grained contrastive alignment."""
    # body(36) + landmarks(21) + palm_6d(12) + key6 canon LH(18) + key6 canon RH(18) + face(13) = 118-D
    key6 = [4, 5, 8, 12, 16, 20]
    palm_6d = matrix_to_rot6d(st["palm_rot"]).flatten(-2)
    lh_k = st["lhand_c"][..., key6, :].flatten(-2)
    rh_k = st["rhand_c"][..., key6, :].flatten(-2)
    return torch.cat(
        [st["body"].flatten(-2), st["landmarks"].flatten(-2), palm_6d, lh_k, rh_k, st["face"]],
        dim=-1,
    )


class TrainOnlyContrastiveSignReader(nn.Module):
    """Self-contained train-only FILIP-style fine-grained token-to-frame contrastive sign reader.

    Trained strictly on the target corpus's official `train` split using frozen Qwen3 text embeddings
    vs 3D chereme features (NEVER touches val, test, or MaDiS SiCLIP!).
    """

    def __init__(self, text_dim: int = 1024, feat3d_dim: int = 118, width: int = 384, proj_dim: int = 256, layers: int = 3, heads: int = 6):
        super().__init__()
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, width),
            nn.SiLU(),
            nn.Linear(width, proj_dim),
        )
        self.mot_in = nn.Sequential(nn.LayerNorm(feat3d_dim), nn.Linear(feat3d_dim, width))
        self.mot_blocks = nn.ModuleList([RoPETransformerBlock(width, heads=heads, dropout=0.10) for _ in range(layers)])
        self.mot_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, proj_dim))
        self.logit_scale = nn.Parameter(torch.tensor(2.659))  # exp(2.659) ~= 14.3

    def encode_text(self, h_text: Tensor, text_mask: Tensor) -> Tensor:
        return F.normalize(zero_pad(self.text_proj(h_text.float()), text_mask), dim=-1, eps=1e-6)

    def encode_motion(self, feat3d: Tensor, mot_mask: Tensor) -> Tensor:
        h = zero_pad(self.mot_in(feat3d.float()), mot_mask)
        for blk in self.mot_blocks:
            h = blk(h, mot_mask)
        return F.normalize(zero_pad(self.mot_proj(h), mot_mask), dim=-1, eps=1e-6)

    def pairwise_logits(self, t_emb: Tensor, t_mask: Tensor, m_emb: Tensor, m_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Fine-grained token-to-frame softmax-pooled similarity matrices [B_t, B_m]."""
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        # t_emb: [Bt, L, D], m_emb: [Bm, S, D] -> sim: [Bt, Bm, L, S]
        sim = torch.einsum("ald,bsd->abls", t_emb, m_emb) * scale
        tm = t_mask.to(torch.bool)
        mm = m_mask.to(torch.bool)
        comb = tm[:, None, :, None] & mm[None, :, None, :]
        sim_m = sim.masked_fill(~comb, -1e4)

        w_m = F.softmax(sim_m, dim=-1)
        s_t = (w_m * sim).sum(dim=-1)  # [Bt, Bm, L]
        logits_t2m = (s_t * tm[:, None, :].float()).sum(dim=-1) / tm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)

        w_t = F.softmax(sim_m, dim=-2)
        s_m = (w_t * sim).sum(dim=-2)  # [Bt, Bm, S]
        logits_m2t = (s_m * mm[None, :, :].float()).sum(dim=-1) / mm.float().sum(dim=-1).unsqueeze(0).clamp_min(1.0)
        return logits_t2m, logits_m2t

    def contrastive_loss(self, t_emb: Tensor, t_mask: Tensor, m_emb: Tensor, m_mask: Tensor, text_hashes: Tensor) -> dict[str, Tensor]:
        lt2m, lm2t = self.pairwise_logits(t_emb, t_mask, m_emb, m_mask)
        bsz = lt2m.shape[0]
        labels = torch.arange(bsz, device=lt2m.device)
        # Mask out off-diagonal identical texts (important on CSL-Daily which has multi-signer repeats!)
        same_txt = (text_hashes[:, None] == text_hashes[None, :]) & (~torch.eye(bsz, dtype=torch.bool, device=lt2m.device))
        lt2m_c = lt2m.masked_fill(same_txt, -1e4)
        lm2t_c = lm2t.masked_fill(same_txt, -1e4)
        loss = 0.5 * (F.cross_entropy(lt2m_c, labels) + F.cross_entropy(lm2t_c.T, labels))
        with torch.no_grad():
            r1 = (lm2t_c.T.argmax(dim=-1) == labels).float().mean()
        return {"loss": loss, "r1": r1}
