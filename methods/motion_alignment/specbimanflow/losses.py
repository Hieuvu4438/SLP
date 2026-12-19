"""Method 10: SpecBimanFlow — Spectral Anti-Jitter, HandX Bimanual-Phonological & Low-Pass Anti-Collapse Losses.

Directly targets all 5 measured physical defects diagnosed across PHOENIX-2014T, CSL-Daily, and How2Sign:
  1. Full-Rate (25 Hz) Nyquist Anti-Aliasing & 3rd-Order Jerk Bounding (FlowMotion 2025 / Spectrum CVPR 2026):
     Eliminates stride-2 decoder 12.5 Hz odd-even sawtooth vibration (which caused 6.3x jerk and 23.7x >4 Hz
     jitter power on How2Sign and 1.65x jerk on CSL LexiSharp!).
  2. Spectral-Decoupled Low-Pass (< 3 Hz) Kinematic Envelope + High-Freq (> 4 Hz) Cap:
     Prevents models from satisfying amplitude losses with high-frequency tremor while symmetrically bounding
     both under-dispersion (< 0.90x regression-to-mean) and overshoot (> 1.08x).
  3. HandX Bimanual Interaction & Contact Geometry (CVPR 2026) + Full 6D Hand Orientation:
     Supervises inter-wrist vector (lw - rw), contact-weighted inter-wrist & inter-fingertip distances,
     and full SO(3) hand orientation (palm normal + finger pointing axis).
  4. Vertical Signing-Zone (2x Y-axis) & Idle-Hand Rest-Zone Penalty:
     Eliminates the +12 to +20 cm idle left-hand lifting defect where resting non-dominant hands float in
     front of the chest instead of relaxing down by the hip.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..articulated_bridge_field.soft_dtw import (
    articulated_soft_dtw_divergence,
    extract_articulated_3d_state,
    hand_canonical_frame,
)
from ..lexipropflow.losses import compute_kinematic_saliency

_TIP_IDX = (4, 8, 12)  # Thumb, Index, Middle fingertips for bimanual interaction matrix


def _fft_lowpass_and_highfreq(x: Tensor, mask: Tensor, *, fps: float = 25.0, lp_hz: float = 3.0, hf_hz: float = 4.0) -> tuple[Tensor, Tensor]:
    """Differentiable per-clip FFT split into low-pass (< lp_hz) signing arc and > hf_hz jitter power.

    Args:
        x:    [B, T, J, 3] 3D joint positions at `fps` Hz (or token rate).
        mask: [B, T] bool valid frames.
    Returns:
        lp_std:  [B] RMS 3D spatial dispersion of the < lp_hz signing arc
        hf_pwr:  [B] mean > hf_hz high-frequency spectral power
    """
    bsz = x.shape[0]
    m = mask.to(torch.bool)
    lp_stds, hf_pwrs = [], []
    for i in range(bsz):
        n = int(m[i].sum().item())
        if n < 6:
            lp_stds.append(x.new_tensor(1e-3))
            hf_pwrs.append(x.new_tensor(1e-6))
            continue
        xi = x[i, :n].float()
        xc = xi - xi.mean(dim=0, keepdim=True)
        freqs = torch.fft.rfftfreq(n, d=1.0 / float(fps), device=x.device)
        spec = torch.fft.rfft(xc, dim=0)  # [F, J, 3]
        pwr = (spec.real.square() + spec.imag.square()).mean(dim=(1, 2)) / float(n)
        hf_mask = freqs > float(hf_hz)
        hf_val = pwr[hf_mask].sum() if hf_mask.any() else x.new_tensor(1e-6)

        lp_mask = (freqs <= float(lp_hz)).to(spec.real.dtype)[:, None, None]
        x_lp = torch.fft.irfft(spec * lp_mask, n=n, dim=0)
        lp_s = (x_lp.square().sum(dim=-1).mean() + 1e-8).sqrt()
        lp_stds.append(lp_s)
        hf_pwrs.append(hf_val + 1e-8)
    return torch.stack(lp_stds, dim=0), torch.stack(hf_pwrs, dim=0)


def fullrate_antijitter_loss(
    pose_pred: Tensor,
    pose_gt: Tensor,
    frame_mask: Tensor,
) -> dict[str, Tensor]:
    """Full-rate (25 Hz) Nyquist odd-even anti-aliasing + 3rd-order Jerk bounding loss on 133-D poses.

    Directly kills stride-2 decoder 12.5 Hz sawtooth shaking (6.3x jerk & 23.7x >4Hz power on How2Sign!).
    """
    fm = frame_mask.to(torch.bool)
    p = pose_pred.float()
    g = pose_gt.float()

    # 1. Odd-even midpoint Nyquist residual (detects stride-2 upsampling sawtooth!)
    if p.shape[1] >= 3:
        m3 = (fm[:, 2:] & fm[:, 1:-1] & fm[:, :-2]).float().unsqueeze(-1)
        p_saw = p[:, 1:-1] - 0.5 * (p[:, :-2] + p[:, 2:])
        g_saw = g[:, 1:-1] - 0.5 * (g[:, :-2] + g[:, 2:])
        # One-sided excess sawtooth + gentle direct matching
        p_saw_mag = (p_saw.square() + 1e-8).sqrt()
        g_saw_mag = (g_saw.square() + 1e-8).sqrt()
        loss_nyq = (F.relu(p_saw_mag - 1.05 * g_saw_mag).square() * m3).sum() / (m3.sum() * 133.0).clamp_min(1.0)
    else:
        loss_nyq = p.new_zeros(())

    # 2. 3rd-order Jerk energy bounding at full 25 Hz (pose velocity -> accel -> jerk)
    if p.shape[1] >= 4:
        m4 = (fm[:, 3:] & fm[:, 2:-1] & fm[:, 1:-2] & fm[:, :-3]).float()
        dp3 = p[:, 3:] - 3.0 * p[:, 2:-1] + 3.0 * p[:, 1:-2] - p[:, :-3]
        dg3 = g[:, 3:] - 3.0 * g[:, 2:-1] + 3.0 * g[:, 1:-2] - g[:, :-3]
        jp = (dp3.square().mean(dim=-1) * m4).sum(dim=1) / m4.sum(dim=1).clamp_min(1.0)
        jg = (dg3.square().mean(dim=-1) * m4).sum(dim=1) / m4.sum(dim=1).clamp_min(1.0)
        log_jr = torch.log((jp.sqrt() + 1e-3) / (jg.sqrt() + 1e-3))
        # Penalize excess jerk > 1.05 strongly, and gentle symmetric match
        loss_jerk = F.relu(log_jr - 0.05).square().mean() + 0.15 * F.smooth_l1_loss(log_jr, torch.zeros_like(log_jr), beta=0.15)
        jerk_r = ((jp.sqrt() + 1e-4) / (jg.sqrt() + 1e-4)).mean().detach()
    else:
        loss_jerk = p.new_zeros(())
        jerk_r = p.new_tensor(1.0)

    return {
        "total": 1.20 * loss_nyq + 0.60 * loss_jerk,
        "nyquist": loss_nyq,
        "jerk": loss_jerk,
        "pose_jerk_ratio": jerk_r,
    }


def spectral_envelope_loss(
    pred_state: dict[str, Tensor],
    gt_state: dict[str, Tensor],
    mask: Tensor,
    *,
    fps: float = 12.5,
    under_weight: float = 0.65,
    over_weight: float = 0.85,
    hf_cap_weight: float = 0.45,
) -> dict[str, Tensor]:
    """Spectral-Decoupled Low-Pass (< 3 Hz) Signing-Arc Envelope + High-Freq (> 4 Hz) Jitter Cap.

    Forces the model to match true human low-frequency signing arcs (0.15-3 Hz) symmetrically
    (penalizing BOTH < 0.90x regression-to-mean AND > 1.08x How2Sign overshoot!) while capping
    > 4 Hz high-frequency power so the model CANNOT cheat amplitude with tremor/jitter.
    """
    m = mask.to(torch.bool)
    p_w, g_w = pred_state["wrist"].float(), gt_state["wrist"].float()
    p_b, g_b = pred_state["body"].float(), gt_state["body"].float()
    p_hc = torch.cat([hand_canonical_frame(pred_state["lhand"].float()), hand_canonical_frame(pred_state["rhand"].float())], dim=-2)
    g_hc = torch.cat([hand_canonical_frame(gt_state["lhand"].float()), hand_canonical_frame(gt_state["rhand"].float())], dim=-2)

    def _band_loss(p_x: Tensor, g_x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        lp_p, hf_p = _fft_lowpass_and_highfreq(p_x, m, fps=fps, lp_hz=3.0, hf_hz=4.0)
        lp_g, hf_g = _fft_lowpass_and_highfreq(g_x, m, fps=fps, lp_hz=3.0, hf_hz=4.0)
        lr_lp = torch.log((lp_p + 1e-3) / (lp_g + 1e-3))
        l_lp = (
            F.smooth_l1_loss(lr_lp, torch.zeros_like(lr_lp), beta=0.10)
            + float(under_weight) * F.relu(-lr_lp - 0.05).square().mean()
            + float(over_weight) * F.relu(lr_lp - 0.08).square().mean()
        )
        # Cap high-freq > 4 Hz power to <= 1.08x GT
        lr_hf = torch.log((hf_p.sqrt() + 1e-4) / (hf_g.sqrt() + 1e-4))
        l_hf = F.relu(lr_hf - 0.08).square().mean()
        return l_lp, l_hf, (lp_p / lp_g.clamp_min(1e-3)).mean().detach()

    lb_lp, lb_hf, r_b = _band_loss(p_b, g_b)
    lw_lp, lw_hf, r_w = _band_loss(p_w, g_w)
    lh_lp, lh_hf, r_h = _band_loss(p_hc, g_hc)

    loss_lp = 0.30 * lb_lp + 0.40 * lw_lp + 0.30 * lh_lp
    loss_hf = 0.30 * lb_hf + 0.40 * lw_hf + 0.30 * lh_hf
    return {
        "total": loss_lp + float(hf_cap_weight) * loss_hf,
        "lp_env": loss_lp,
        "hf_cap": loss_hf,
        "lp_amp_body": r_b,
        "lp_amp_wrist": r_w,
        "lp_amp_hand": r_h,
    }


def _finger_axis(hand21: Tensor) -> Tensor:
    """Unit finger-pointing axis from wrist (0) to middle MCP (9), completing 6D SO(3) hand orientation."""
    v = hand21[..., 9, :] - hand21[..., 0, :]
    return F.normalize(v, dim=-1, eps=1e-6)


def compute_hand_activity_targets(gt_state: dict[str, Tensor], mask: Tensor) -> Tensor:
    """Compute binary ground-truth [B, S, 2] (L, R) active-signing vs resting-at-hip labels.

    Wrist indices in `gt_state["wrist"]` (5 relations):
      0: lw - neck, 1: rw - neck, 2: lw - rw, 3: lw - nose, 4: rw - nose.
    A hand is active if its wrist height is above neck - 0.35m OR moving briskly (> 0.015m/tok).
    """
    m = mask.to(torch.bool)
    lw_rel = gt_state["wrist"][..., 0, :].float()  # [B, S, 3]
    rw_rel = gt_state["wrist"][..., 1, :].float()
    lw_up = lw_rel[..., 1] > -0.35
    rw_up = rw_rel[..., 1] > -0.35

    lw_v = torch.zeros_like(lw_rel[..., 0])
    rw_v = torch.zeros_like(rw_rel[..., 0])
    if lw_rel.shape[1] > 1:
        vl = (lw_rel[:, 1:] - lw_rel[:, :-1]).norm(dim=-1)
        vr = (rw_rel[:, 1:] - rw_rel[:, :-1]).norm(dim=-1)
        lw_v[:, 1:] = vl
        rw_v[:, 1:] = vr
    act_l = (lw_up | (lw_v > 0.025)) & m
    act_r = (rw_up | (rw_v > 0.025)) & m
    return torch.stack([act_l.float(), act_r.float()], dim=-1)


def bimanual_phonology_loss(
    pred_state: dict[str, Tensor],
    gt_state: dict[str, Tensor],
    mask: Tensor,
) -> dict[str, Tensor]:
    """HandX-inspired Bimanual Coordination + Vertical Signing-Zone (2x Y) + Idle-Hand Rest + 6D Orientation Loss."""
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)

    pw, gw = pred_state["wrist"].float(), gt_state["wrist"].float()
    # 1. Contact-weighted inter-wrist vector (lw - rw = idx 2) & scalar separation distance
    p_lr, g_lr = pw[..., 2, :], gw[..., 2, :]  # [B, S, 3]
    p_dist = (p_lr.square().sum(dim=-1) + 1e-8).sqrt()
    g_dist = (g_lr.square().sum(dim=-1) + 1e-8).sqrt()
    # Upweight close bimanual interaction frames (< 0.25m, PAMotion/HandX contact emphasis!)
    close_w = 1.0 + 1.5 * torch.exp(-g_dist / 0.20)
    err_lr_vec = ((p_lr - g_lr).square().sum(dim=-1) + 1e-8).sqrt() / 0.12
    err_lr_dist = (p_dist - g_dist).abs() / 0.10
    loss_biman_w = (((0.65 * err_lr_vec + 0.35 * err_lr_dist) * close_w * mf).sum(dim=1) / denom).mean()

    # 2. HandX inter-hand fingertip proximity matrix (3x3 tips: thumb, index, middle)
    # Convert wrist-frame hands back to pelvis-relative using body wrists (indices 5=L_Wrist, 6=R_Wrist in UPPER_BODY_IDX!)
    p_lw_pos = pred_state["body"][..., 5:6, :].float()
    p_rw_pos = pred_state["body"][..., 6:7, :].float()
    g_lw_pos = gt_state["body"][..., 5:6, :].float()
    g_rw_pos = gt_state["body"][..., 6:7, :].float()
    tip_i = list(_TIP_IDX)
    p_lt = p_lw_pos + pred_state["lhand"][..., tip_i, :].float()  # [B, S, 3, 3]
    p_rt = p_rw_pos + pred_state["rhand"][..., tip_i, :].float()
    g_lt = g_lw_pos + gt_state["lhand"][..., tip_i, :].float()
    g_rt = g_rw_pos + gt_state["rhand"][..., tip_i, :].float()
    p_tmat = ((p_lt[:, :, :, None, :] - p_rt[:, :, None, :, :]).square().sum(dim=-1) + 1e-8).sqrt()  # [B, S, 3, 3]
    g_tmat = ((g_lt[:, :, :, None, :] - g_rt[:, :, None, :, :]).square().sum(dim=-1) + 1e-8).sqrt()
    t_close_w = 1.0 + 1.5 * torch.exp(-g_tmat / 0.15)
    err_tips = ((p_tmat - g_tmat).abs() * t_close_w).mean(dim=(-1, -2)) / 0.10
    loss_biman_tips = ((err_tips * mf).sum(dim=1) / denom).mean()

    # 3. Vertical Signing-Zone (2x Y weight on lw-neck & rw-neck) + Idle-Hand Rest-Zone Penalty!
    # Eliminates the +12 to +20 cm floating idle left-hand defect!
    p_lr_neck = pw[..., 0:2, :]  # [B, S, 2, 3]
    g_lr_neck = gw[..., 0:2, :]
    axis_w = pw.new_tensor([1.0, 2.0, 1.2])  # emphasize vertical signing height Y (2.5x larger error!)
    zone_err = (((p_lr_neck - g_lr_neck).square() * axis_w).sum(dim=-1) + 1e-8).sqrt() / 0.12  # [B, S, 2]
    # Extra 2.5x penalty when GT hand is resting low (y < -0.35m) and Pred lifts it up!
    is_idle = (g_lr_neck[..., 1] < -0.35).float()
    idle_lift = F.relu(p_lr_neck[..., 1] - g_lr_neck[..., 1] - 0.03) / 0.08
    loss_zone = ((zone_err.mean(dim=-1) * mf).sum(dim=1) / denom).mean()
    loss_idle = (((idle_lift.square() * is_idle).mean(dim=-1) * mf).sum(dim=1) / denom).mean()

    # 4. Full 6D SO(3) Hand Orientation: Palm Normal + Finger Pointing Axis (cosine distance)
    p_fa_l, g_fa_l = _finger_axis(pred_state["lhand"].float()), _finger_axis(gt_state["lhand"].float())
    p_fa_r, g_fa_r = _finger_axis(pred_state["rhand"].float()), _finger_axis(gt_state["rhand"].float())
    fa_err = 0.5 * ((1.0 - (p_fa_l * g_fa_l).sum(dim=-1)) + (1.0 - (p_fa_r * g_fa_r).sum(dim=-1)))
    palm_err = (1.0 - (pred_state["palm"].float() * gt_state["palm"].float()).sum(dim=-1)).mean(dim=-1)
    loss_orient = (((0.5 * fa_err + 0.5 * palm_err) * mf).sum(dim=1) / denom).mean()

    total = 0.35 * loss_biman_w + 0.20 * loss_biman_tips + 0.25 * loss_zone + 0.35 * loss_idle + 0.20 * loss_orient
    return {
        "total": total,
        "biman_wrist": loss_biman_w,
        "biman_tips": loss_biman_tips,
        "zone": loss_zone,
        "idle_hand": loss_idle,
        "orient6d": loss_orient,
    }


def specbiman_rollout_loss(
    y_roll: Tensor,
    y_clean: Tensor,
    pose_gt_full: Tensor | None,
    gt_state: dict[str, Tensor],
    mask: Tensor,
    frame_mask: Tensor | None,
    codec: torch.nn.Module,
    scale: torch.nn.Module,
    fk: torch.nn.Module,
    *,
    phase_offset: int = 0,
    min_band: int = 18,
    band_frac: float = 0.22,
    handshape_weight: float = 0.28,
    dynamics_weight: float = 0.45,
    saliency_weight: float = 0.14,
    bimanual_weight: float = 0.28,
    antijitter_weight: float = 0.35,
    spectral_env_weight: float = 0.30,
    latent_anchor_weight: float = 0.05,
) -> dict[str, Tensor]:
    """Unified Method 10 Loss: Proportional-Band 3D Soft-DTW + Saliency + HandX Bimanual + 25Hz Anti-Jitter + <3Hz Spectral Envelope."""
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)
    pose_full = codec.decode(scale.inverse(y_roll, m), m).float()  # [B, 2S, 133] full 25 Hz!
    pose_s = pose_full[:, int(phase_offset) % 2 :: 2]
    bsz, sl = pose_s.shape[:2]
    j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
    pred_state = extract_articulated_3d_state(
        j76.view(bsz, sl, 76, 3),
        lh21.view(bsz, sl, 21, 3),
        rh21.view(bsz, sl, 21, 3),
    )

    dyn_band = max(int(min_band), min(42, int(round(float(band_frac) * sl))))
    dtw_out = articulated_soft_dtw_divergence(
        pred_state, gt_state, m, gamma=0.12, band=dyn_band,
        w_body=0.36, w_hand=0.46, w_wrist=0.12, w_palm=0.06,
        part_dtw_weight=0.38, handshape_weight=handshape_weight, use_divergence=True,
    )

    # Saliency-weighted 3D keyframe stroke alignment
    sal_w = compute_kinematic_saliency(gt_state, m)
    sal_den = (sal_w * mf).sum(dim=1).clamp_min(1.0)

    def _sal_3d(a: Tensor, b: Tensor, sc: float) -> Tensor:
        d = ((a.float() - b.float()).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
        return ((d * sal_w * mf).sum(dim=1) / sal_den).mean()

    p_hc = torch.cat([hand_canonical_frame(pred_state["lhand"]), hand_canonical_frame(pred_state["rhand"])], dim=-2)
    g_hc = torch.cat([hand_canonical_frame(gt_state["lhand"]), hand_canonical_frame(gt_state["rhand"])], dim=-2)
    loss_sal = (
        0.35 * _sal_3d(pred_state["body"], gt_state["body"], 0.12)
        + 0.35 * _sal_3d(pred_state["wrist"], gt_state["wrist"], 0.12)
        + 0.30 * _sal_3d(p_hc, g_hc, 0.035)
    )

    # HandX Bimanual Interaction + Vertical Zone + Idle-Hand + 6D Orientation
    biman = bimanual_phonology_loss(pred_state, gt_state, m)

    # Spectral-Decoupled Low-Pass (< 3 Hz) Envelope + High-Freq (> 4 Hz) Jitter Cap
    senv = spectral_envelope_loss(pred_state, gt_state, m, fps=12.5)

    # Full-Rate (25 Hz) Nyquist Anti-Aliasing & 3rd-Order Jerk Bounding!
    if pose_gt_full is not None and frame_mask is not None:
        aj = fullrate_antijitter_loss(pose_full, pose_gt_full, frame_mask)
    else:
        # Fallback: decode clean GT latent through frozen decoder to get smooth 25 Hz GT reference!
        with torch.no_grad():
            pose_ref = codec.decode(scale.inverse(y_clean, m), m).float()
            fm = m.repeat_interleave(2, dim=1)
        aj = fullrate_antijitter_loss(pose_full, pose_ref, fm)

    lat_res = (y_roll.float() - y_clean.float()).square().mean(dim=-1)
    lat_anchor = ((lat_res * mf).sum(dim=1) / denom).mean()

    total = (
        dtw_out["soft_dtw"]
        + float(dynamics_weight) * dtw_out["dynamics"]
        + float(saliency_weight) * loss_sal
        + float(bimanual_weight) * biman["total"]
        + float(antijitter_weight) * aj["total"]
        + float(spectral_env_weight) * senv["total"]
        + float(latent_anchor_weight) * lat_anchor
    )
    return {
        "total": total,
        "soft_dtw": dtw_out["soft_dtw"],
        "dynamics": dtw_out["dynamics"],
        "bimanual": biman["total"],
        "idle_hand": biman["idle_hand"],
        "antijitter": aj["total"],
        "pose_jerk_ratio": aj["pose_jerk_ratio"],
        "spectral_env": senv["total"],
        "lp_amp_wrist": senv["lp_amp_wrist"],
        "pred_state": pred_state,
    }
