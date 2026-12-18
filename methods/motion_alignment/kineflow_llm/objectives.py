"""Differentiable 3D rollout phonological + contrastive semantic objectives for KineFlow-LLM.

Zero external evaluator leakage: semantic supervision uses ONLY the train-only
ContrastiveLinearPathReader functionals (never SiCLIP).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..articulated_bridge_field.semantic_reader import multiscale_temporal_basis
from ..articulated_bridge_field.soft_dtw import (
    articulated_soft_dtw_divergence,
    extract_articulated_3d_state,
)


def anchor_latent_objective(
    mu_anchor: Tensor,
    y_clean: Tensor,
    mask: Tensor,
    *,
    readouts: dict[str, tuple[Tensor, Tensor]] | None = None,
    body_pts: Tensor | None = None,
    hand_pts: Tensor | None = None,
    hand_boost: float = 1.35,
    vel_weight: float = 0.35,
    geo_weight: float = 0.65,
) -> dict[str, Tensor]:
    """Part-weighted MSE + velocity + optional 3D affine physical readout anchor loss."""
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)
    w = y_clean.new_tensor([1.0] * 24 + [float(hand_boost)] * 48 + [0.65] * 24)

    err = (mu_anchor.float() - y_clean.float()).square()
    pos = (((err * w).sum(dim=-1) / w.sum()) * mf).sum(dim=1) / denom
    loss_pos = pos.mean()

    if y_clean.shape[1] > 1:
        pm = (m[:, 1:] & m[:, :-1]).float()
        dv = (
            (mu_anchor[:, 1:].float() - mu_anchor[:, :-1].float())
            - (y_clean[:, 1:].float() - y_clean[:, :-1].float())
        ).square()
        vel = (((dv * w).sum(dim=-1) / w.sum()) * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
        loss_vel = vel.mean()
    else:
        loss_vel = loss_pos.new_zeros(())

    loss_geo = loss_pos.new_zeros(())
    if readouts is not None and body_pts is not None and hand_pts is not None:
        wb, bb, sb = readouts["body"]
        wh, bh, sh = readouts["hand"]
        pred_b = mu_anchor.float() @ wb + bb
        pred_h = mu_anchor.float() @ wh + bh
        truth_b = body_pts.float() / sb
        truth_h = hand_pts.float() / sh
        eb = ((pred_b - truth_b).square().mean(dim=-1) + 1e-5).sqrt()
        eh = ((pred_h - truth_h).square().mean(dim=-1) + 1e-5).sqrt()
        gb = ((eb * mf).sum(dim=1) / denom).mean()
        gh = ((eh * mf).sum(dim=1) / denom).mean()
        loss_geo = 0.45 * gb + 0.55 * gh

    return {
        "total": loss_pos + float(vel_weight) * loss_vel + float(geo_weight) * loss_geo,
        "pos": loss_pos,
        "vel": loss_vel,
        "geo": loss_geo,
    }


def rollout_semantic_margin_loss(
    y_roll: Tensor,
    mask: Tensor,
    batch_functionals: Tensor,
    batch_labels: Tensor,
    bank_functionals: Tensor,
    bank_labels: Tensor,
    *,
    bin_scales: tuple[int, ...] = (4, 8),
    top_k_neg: int = 8,
    margin: float = 2.0,
) -> dict[str, Tensor]:
    """Train-only global-bank hard-negative semantic margin loss on rolled-out continuous trajectories.

    Mines the top-K hardest non-identical captions from the entire training functional bank
    (e.g., all 7,092 PHOENIX or 18,399 CSL train captions) using the frozen train-only
    ContrastiveLinearPathReader functionals F_phi(c) in R^{M x D}.
    """
    basis = multiscale_temporal_basis(mask, bin_scales)  # [B, M, S]
    pooled = torch.bmm(basis, y_roll.float())  # [B, M, D]
    bsz = pooled.shape[0]
    p_flat = pooled.reshape(bsz, -1)  # [B, MD]
    f_pos = batch_functionals.float().reshape(bsz, -1)  # [B, MD]
    pos_score = (p_flat * f_pos).sum(dim=-1)  # [B]

    # Mine hardest negatives across full bank without building gradients through the full bank matmul
    with torch.no_grad():
        f_bank_flat = bank_functionals.reshape(bank_functionals.shape[0], -1)
        all_scores = (p_flat.detach().to(f_bank_flat.dtype) @ f_bank_flat.T).float()  # [B, N_bank]
        same_cls = batch_labels[:, None] == bank_labels[None, :]
        all_scores = all_scores.masked_fill(same_cls, -1e9)
        k = min(int(top_k_neg), max(1, bank_functionals.shape[0] - 1))
        neg_idx = all_scores.topk(k, dim=1).indices  # [B, K]

    f_neg = bank_functionals[neg_idx].float().reshape(bsz, k, -1)  # [B, K, MD]
    neg_scores = torch.einsum("bd,bkd->bk", p_flat, f_neg)  # [B, K]

    # Smooth margin shortfall: softplus(margin - (pos - neg))
    shortfall = F.softplus(float(margin) - (pos_score[:, None] - neg_scores), beta=2.0)
    loss = shortfall.mean()
    with torch.no_grad():
        acc = (pos_score[:, None] > neg_scores).all(dim=1).float().mean()
        mean_gap = (pos_score[:, None] - neg_scores).mean()
    return {"loss": loss, "acc": acc, "gap": mean_gap}


def rollout_3d_phonological_loss(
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
    band: int = 8,
    w_body: float = 0.36,
    w_hand: float = 0.46,
    w_wrist: float = 0.12,
    w_palm: float = 0.06,
    part_dtw_weight: float = 0.38,
    handshape_weight: float = 0.22,
    direct_weight: float = 0.10,
    dynamics_weight: float = 0.60,
    latent_anchor_weight: float = 0.12,
) -> dict[str, Tensor]:
    """End-to-end differentiable 3D articulated Soft-DTW Divergence + kinematics on rolled-out latents."""
    m = mask.to(torch.bool)
    mf = m.float()
    pose = codec.decode(scale.inverse(y_roll, m), m).float()
    pose_s = pose[:, int(phase_offset) % 2 :: 2]  # [B, S, 133]
    bsz, sl = pose_s.shape[:2]
    j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
    pred_state = extract_articulated_3d_state(
        j76.view(bsz, sl, 76, 3),
        lh21.view(bsz, sl, 21, 3),
        rh21.view(bsz, sl, 21, 3),
    )

    dtw_out = articulated_soft_dtw_divergence(
        pred_state,
        gt_state,
        m,
        gamma=gamma,
        band=band,
        w_body=w_body,
        w_hand=w_hand,
        w_wrist=w_wrist,
        w_palm=w_palm,
        part_dtw_weight=part_dtw_weight,
        handshape_weight=handshape_weight,
        use_divergence=True,
    )

    # Gentle latent manifold anchor keeps codec decoder inside its calibrated support
    lat_res = (y_roll.float() - y_clean.float()).square().mean(dim=-1)
    lat_anchor = ((lat_res * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)).mean()

    total = (
        dtw_out["soft_dtw"]
        + float(direct_weight) * dtw_out["direct_3d"]
        + float(dynamics_weight) * dtw_out["dynamics"]
        + float(latent_anchor_weight) * lat_anchor
    )
    return {
        "total": total,
        "soft_dtw": dtw_out["soft_dtw"],
        "handshape": dtw_out["handshape"],
        "dynamics": dtw_out["dynamics"],
        "direct_3d": dtw_out["direct_3d"],
        "lat_anchor": lat_anchor,
        "pred_state": pred_state,
    }
