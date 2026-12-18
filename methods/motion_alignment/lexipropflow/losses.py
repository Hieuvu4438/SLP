"""Long-Horizon Phonological Saliency, Proportional-Band 3D Soft-DTW, and Local-Windowed Envelope Losses.

Directly targets the long-sentence chest-box collapse and missed lexical strokes observed on
CSL-Daily and How2Sign:
  1. Self-Supervised 3D Phonological Saliency (`compute_kinematic_saliency`):
     Identifies high-excursion lexical strokes & active finger articulations directly from GT
     SMPL-X 3D kinematics (zero external segmenter!), upweighting salient sign keyframes up to 1.75x.
  2. Local-Windowed 3D Kinematic Envelope (`windowed_kinematic_envelope_loss`):
     Applies our asymmetric log-ratio dispersion / peak90 / stroke-energy matching BOTH globally
     AND across sliding 24-token (~2s) local windows so long 280-frame sentences cannot hide
     chest-box regression-to-mean behind short-clip amplitude averages.
  3. Proportional-Band 3D Rollout Loss (`lexi_rollout_3d_loss`):
     Scales the Soft-DTW Sakoe-Chiba band dynamically to max(min_band, round(band_frac * S))
     and adds saliency-weighted 3D stroke-peak + canonical handshape alignment.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..articulated_bridge_field.soft_dtw import (
    articulated_soft_dtw_divergence,
    extract_articulated_3d_state,
    hand_canonical_frame,
)
from ..unipropflow.anti_collapse import kinematic_envelope_loss


@torch.no_grad()
def compute_kinematic_saliency(
    gt_state: dict[str, Tensor],
    mask: Tensor,
    *,
    min_w: float = 0.70,
    max_w: float = 1.75,
) -> Tensor:
    """Compute self-supervised per-token 3D phonological stroke/keyframe saliency weights [B, S].

    High weights highlight frames where wrists reach far from the clip mean, move briskly into a
    sign stroke, or articulate crisp canonical finger handshapes — without any gloss/segmenter.
    Normalized to mean 1.0 over valid tokens per clip.
    """
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1, keepdim=True).clamp_min(1.0)

    wrist = gt_state["wrist"].float()  # [B, S, 5, 3]
    w_mean = (wrist * mf[:, :, None, None]).sum(dim=1, keepdim=True) / denom[:, :, None, None]
    w_exc = ((wrist - w_mean).square().sum(dim=-1).mean(dim=-1) + 1e-8).sqrt()  # [B, S]

    w_vel = torch.zeros_like(w_exc)
    if wrist.shape[1] > 1:
        v = ((wrist[:, 1:] - wrist[:, :-1]).square().sum(dim=-1).mean(dim=-1) + 1e-8).sqrt()
        w_vel[:, 1:] = v
        w_vel[:, :-1] = 0.5 * (w_vel[:, :-1] + v)

    hc = torch.cat(
        [hand_canonical_frame(gt_state["lhand"].float()), hand_canonical_frame(gt_state["rhand"].float())],
        dim=-2,
    )
    h_mean = (hc * mf[:, :, None, None]).sum(dim=1, keepdim=True) / denom[:, :, None, None]
    h_exc = ((hc - h_mean).square().sum(dim=-1).mean(dim=-1) + 1e-8).sqrt()

    def _norm(v: Tensor) -> Tensor:
        mu = (v * mf).sum(dim=1, keepdim=True) / denom
        return v / mu.clamp_min(1e-4)

    raw = 0.45 * _norm(w_exc) + 0.30 * _norm(w_vel) + 0.25 * _norm(h_exc)
    w = raw.clamp(float(min_w), float(max_w)) * mf
    w_mean_clip = (w.sum(dim=1, keepdim=True) / denom).clamp_min(1e-4)
    return (w / w_mean_clip) * mf


def windowed_kinematic_envelope_loss(
    pred_state: dict[str, Tensor],
    gt_state: dict[str, Tensor],
    mask: Tensor,
    *,
    window: int = 24,
    stride: int = 12,
    under_weight: float = 0.70,
    local_share: float = 0.50,
) -> dict[str, Tensor]:
    """Global + Sliding-Window (2s) 3D Kinematic Envelope Loss to prevent long-sentence chest collapse."""
    glob = kinematic_envelope_loss(pred_state, gt_state, mask, under_weight=under_weight)
    sl = mask.shape[1]
    win = int(window)
    st = max(4, int(stride))
    if sl < win + 4 or float(local_share) <= 0.0:
        return glob

    m = mask.to(torch.bool)
    win_losses: list[Tensor] = []
    for s0 in range(0, sl - win + 1, st):
        wm = m[:, s0 : s0 + win]
        valid_clips = wm.sum(dim=1) >= (win // 2)
        if not valid_clips.any():
            continue
        p_w = {k: v[valid_clips, s0 : s0 + win] for k, v in pred_state.items() if k in ("body", "wrist", "lhand", "rhand")}
        g_w = {k: v[valid_clips, s0 : s0 + win] for k, v in gt_state.items() if k in ("body", "wrist", "lhand", "rhand")}
        w_out = kinematic_envelope_loss(p_w, g_w, wm[valid_clips], under_weight=under_weight)
        win_losses.append(w_out["total"])

    if not win_losses:
        return glob

    local_loss = torch.stack(win_losses).mean()
    alpha = float(local_share)
    total = (1.0 - alpha) * glob["total"] + alpha * local_loss
    out = dict(glob)
    out["total"] = total
    out["local_env"] = local_loss
    out["global_env"] = glob["total"]
    return out


def lexi_rollout_3d_loss(
    y_roll: Tensor,
    y_clean: Tensor,
    gt_state: dict[str, Tensor],
    mask: Tensor,
    codec: torch.nn.Module,
    scale: torch.nn.Module,
    fk: torch.nn.Module,
    *,
    phase_offset: int = 0,
    gamma: float = 0.12,
    min_band: int = 18,
    band_frac: float = 0.22,
    handshape_weight: float = 0.28,
    dynamics_weight: float = 0.55,
    saliency_weight: float = 0.16,
    latent_anchor_weight: float = 0.05,
) -> dict[str, Tensor]:
    """Proportional-Band 3D Soft-DTW + Saliency-Weighted Keyframe Stroke Alignment."""
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)
    pose = codec.decode(scale.inverse(y_roll, m), m).float()
    pose_s = pose[:, int(phase_offset) % 2 :: 2]
    bsz, sl = pose_s.shape[:2]
    j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
    pred_state = extract_articulated_3d_state(
        j76.view(bsz, sl, 76, 3),
        lh21.view(bsz, sl, 21, 3),
        rh21.view(bsz, sl, 21, 3),
    )

    # Dynamic proportional Sakoe-Chiba band so 140-token CSL/How2Sign sentences aren't choked!
    dyn_band = max(int(min_band), min(42, int(round(float(band_frac) * sl))))
    dtw_out = articulated_soft_dtw_divergence(
        pred_state,
        gt_state,
        m,
        gamma=gamma,
        band=dyn_band,
        w_body=0.36,
        w_hand=0.46,
        w_wrist=0.12,
        w_palm=0.06,
        part_dtw_weight=0.38,
        handshape_weight=handshape_weight,
        use_divergence=True,
    )

    # Self-supervised 3D phonological saliency-weighted stroke loss (body + wrist + canonical handshape)
    sal_w = compute_kinematic_saliency(gt_state, m)  # [B, S], mean 1.0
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

    lat_res = (y_roll.float() - y_clean.float()).square().mean(dim=-1)
    lat_anchor = ((lat_res * mf).sum(dim=1) / denom).mean()

    total = (
        dtw_out["soft_dtw"]
        + float(dynamics_weight) * dtw_out["dynamics"]
        + float(saliency_weight) * loss_sal
        + float(latent_anchor_weight) * lat_anchor
    )
    return {
        "total": total,
        "soft_dtw": dtw_out["soft_dtw"],
        "handshape": dtw_out["handshape"],
        "dynamics": dtw_out["dynamics"],
        "saliency": loss_sal,
        "lat_anchor": lat_anchor,
        "pred_state": pred_state,
    }
