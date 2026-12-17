"""Geometric reconstruction losses for the 133-D SOKE motion codec (04_codec.md §3).

Total reconstruction loss:
    L_rec = L_par + 0.1 * L_R + 0.25 * L_B + 0.35 * L_H + 0.2 * L_C + 0.05 * L_P

All reductions are performed in FP32, averaging valid elements per clip first and
then across clips in the batch.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from slp.evaluation.smplx_fk import UPPER_BODY_IDX
from slp.geometry import aa_to_matrix

from ..data.pose import BODY_SLICE, FACE_SLICE, LHAND_SLICE, RHAND_SLICE, ROTATION_SLICE
from .fk import (
    FINGERTIP_IDX,
    HAND_INDEX_MCP_IDX,
    HAND_PINKY_MCP_IDX,
    HAND_WRIST_IDX,
    LWRIST_JOINT_IDX,
    NECK_JOINT_IDX,
    NOSE_JOINT_IDX,
    PELVIS_JOINT_IDX,
    RWRIST_JOINT_IDX,
    DifferentiableSMPLXFK,
)

REGION_SLICES: tuple[slice, ...] = (BODY_SLICE, LHAND_SLICE, RHAND_SLICE, FACE_SLICE)


def _safe_l2(diff: Tensor, eps: float = 1e-12) -> Tensor:
    """Differentiable L2 norm that equals exact 0 at diff=0 with finite gradient everywhere."""
    root_eps = eps ** 0.5
    return (diff.square().sum(dim=-1) + eps).sqrt().sub(root_eps).clamp_min(0.0)


def _clip_mean_from_frame_errors(frame_err: Tensor, mask: Tensor) -> Tensor:
    """Average [B, T] per-frame errors over valid frames of each clip, then over non-empty clips."""
    m = mask.to(dtype=torch.float32)
    counts = m.sum(dim=1)  # [B]
    valid_clips = counts > 0
    if not valid_clips.any():
        return frame_err.new_zeros(())
    per_clip = (frame_err.float() * m).sum(dim=1) / counts.clamp_min(1.0)
    return per_clip[valid_clips].mean()


def _region_weighted_smooth_l1(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    region_weights: Sequence[float] = (0.25, 0.30, 0.30, 0.15),
    beta: float = 0.1,
) -> Tensor:
    """Compute R(h_beta(pred - target)) over 4 regions [30, 45, 45, 13], per-clip then batch."""
    if len(region_weights) != 4:
        raise ValueError(f"Expected 4 region weights, got {len(region_weights)}")
    err = F.smooth_l1_loss(pred.float(), target.float(), beta=beta, reduction="none")  # [B, T, 133]
    total = err.new_zeros(())
    for slc, w in zip(REGION_SLICES, region_weights, strict=True):
        if w == 0.0:
            continue
        frame_err = err[..., slc].mean(dim=-1)  # [B, T]
        total = total + float(w) * _clip_mean_from_frame_errors(frame_err, mask)
    return total


def parameter_loss(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    region_weights: Sequence[float] = (0.25, 0.30, 0.30, 0.15),
    beta: float = 0.1,
    delta_weight: float = 0.5,
    accel_weight: float = 0.1,
) -> dict[str, Tensor]:
    """L_par = R(h_0.1(x_hat - x)) + 0.5 R(h_0.1(d_x_hat - d_x)) + 0.1 R(h_0.1(d2_x_hat - d2_x))."""
    m = mask.to(torch.bool)
    l_pos = _region_weighted_smooth_l1(pred, target, m, region_weights=region_weights, beta=beta)

    if pred.shape[1] > 1 and delta_weight > 0.0:
        d_pred = pred[:, 1:] - pred[:, :-1]
        d_targ = target[:, 1:] - target[:, :-1]
        d_mask = m[:, 1:] & m[:, :-1]
        l_vel = _region_weighted_smooth_l1(
            d_pred, d_targ, d_mask, region_weights=region_weights, beta=beta
        )
    else:
        l_vel = l_pos.new_zeros(())

    if pred.shape[1] > 2 and accel_weight > 0.0:
        d2_pred = (pred[:, 2:] - pred[:, 1:-1]) - (pred[:, 1:-1] - pred[:, :-2])
        d2_targ = (target[:, 2:] - target[:, 1:-1]) - (target[:, 1:-1] - target[:, :-2])
        d2_mask = m[:, 2:] & m[:, 1:-1] & m[:, :-2]
        l_acc = _region_weighted_smooth_l1(
            d2_pred, d2_targ, d2_mask, region_weights=region_weights, beta=beta
        )
    else:
        l_acc = l_pos.new_zeros(())

    l_par = l_pos + float(delta_weight) * l_vel + float(accel_weight) * l_acc
    return {"l_par": l_par, "l_pos": l_pos, "l_vel": l_vel, "l_acc": l_acc}


def chordal_rotation_loss(
    pred_norm: Tensor,
    target_norm: Tensor,
    mask: Tensor,
    mean: Tensor,
    std: Tensor,
    *,
    left_hand_mean: Tensor | None = None,
    right_hand_mean: Tensor | None = None,
) -> Tensor:
    """Squared chordal loss L_R = mean_j ||R_hat_j - R_j||_F^2 / 8 over 41 axis-angle joints.

    Both prediction and target are unnormalized and share the same SMPL-X hand pose mean convention.
    """
    m = mask.to(torch.bool)
    mean_f = mean.to(device=pred_norm.device, dtype=torch.float32)
    std_f = std.to(device=pred_norm.device, dtype=torch.float32)
    p_raw = pred_norm.float() * std_f + mean_f
    t_raw = target_norm.float() * std_f + mean_f

    p_aa = p_raw[..., ROTATION_SLICE]
    t_aa = t_raw[..., ROTATION_SLICE]
    if left_hand_mean is not None or right_hand_mean is not None:
        offset = torch.zeros(123, device=pred_norm.device, dtype=torch.float32)
        if left_hand_mean is not None:
            offset[30:75] = left_hand_mean.to(device=pred_norm.device, dtype=torch.float32)
        if right_hand_mean is not None:
            offset[75:120] = right_hand_mean.to(device=pred_norm.device, dtype=torch.float32)
        p_aa = p_aa + offset
        t_aa = t_aa + offset

    p_aa = p_aa.reshape(*pred_norm.shape[:-1], 41, 3)
    t_aa = t_aa.reshape(*target_norm.shape[:-1], 41, 3)
    r_pred = aa_to_matrix(p_aa)
    r_targ = aa_to_matrix(t_aa)
    # ||R_hat - R||_F^2 / 8 in [0, 1] for SO(3)
    chordal = (r_pred - r_targ).square().sum(dim=(-2, -1)) / 8.0  # [B, T, 41]
    frame_err = chordal.mean(dim=-1)  # [B, T]
    return _clip_mean_from_frame_errors(frame_err, m)


class CodecReconstructionLoss(nn.Module):
    """Complete reconstruction + geometric FK loss (04_codec.md §3)."""

    def __init__(
        self,
        mean: Tensor,
        std: Tensor,
        *,
        fk: DifferentiableSMPLXFK | None = None,
        regions: Sequence[float] = (0.25, 0.30, 0.30, 0.15),
        smooth_l1_beta: float = 0.1,
        delta_weight: float = 0.5,
        accel_weight: float = 0.1,
        chordal_weight: float = 0.1,
        body_fk_weight: float = 0.25,
        hand_fk_weight: float = 0.35,
        wrist_rel_weight: float = 0.2,
        palm_normal_weight: float = 0.05,
        fk_frames_per_clip: int = 32,
        fk_chunk: int = 16,
    ):
        super().__init__()
        self.register_buffer("mean", mean.detach().float().clone(), persistent=False)
        self.register_buffer("std", std.detach().float().clone(), persistent=False)
        self.fk = fk
        self.regions = tuple(float(w) for w in regions)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.delta_weight = float(delta_weight)
        self.accel_weight = float(accel_weight)
        self.chordal_weight = float(chordal_weight)
        self.body_fk_weight = float(body_fk_weight)
        self.hand_fk_weight = float(hand_fk_weight)
        self.wrist_rel_weight = float(wrist_rel_weight)
        self.palm_normal_weight = float(palm_normal_weight)
        self.fk_frames_per_clip = int(fk_frames_per_clip)
        self.fk_chunk = int(fk_chunk)
        self._np_rng = torch.Generator(device="cpu")

        hand_w = torch.ones(21, dtype=torch.float32)
        for idx in FINGERTIP_IDX:
            hand_w[idx] = 2.0
        self.register_buffer("hand_joint_weights", hand_w, persistent=False)
        self.register_buffer(
            "upper_body_idx", torch.tensor(UPPER_BODY_IDX, dtype=torch.long), persistent=False
        )

    def _select_fk_frames(
        self,
        mask: Tensor,
        *,
        all_frames: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, list[int]]:
        """Select up to fk_frames_per_clip valid frames uniformly without replacement per clip.

        Performs index construction on CPU with a single transfer to avoid per-clip CUDA syncs.
        Returns ``(batch_indices [M], frame_indices [M], clip_counts)``.
        """
        mask_cpu = mask.detach().cpu()
        bsz, t_len = mask_cpu.shape
        gen_cpu = None
        if generator is not None:
            gen_cpu = generator if generator.device.type == "cpu" else None
        b_list: list[Tensor] = []
        t_list: list[Tensor] = []
        counts: list[int] = []
        for b in range(bsz):
            row = mask_cpu[b]
            n_valid = int(row.sum().item())
            if n_valid == 0:
                counts.append(0)
                continue
            # Fast path for contiguous prefix masks (always true in collate_motion_clips)
            if bool(row[:n_valid].all().item()):
                if all_frames or self.fk_frames_per_clip <= 0 or n_valid <= self.fk_frames_per_clip:
                    sel = torch.arange(n_valid, dtype=torch.long)
                else:
                    sel = torch.randperm(n_valid, generator=gen_cpu)[: self.fk_frames_per_clip]
            else:
                valid = torch.nonzero(row, as_tuple=False).squeeze(-1)
                if all_frames or self.fk_frames_per_clip <= 0 or n_valid <= self.fk_frames_per_clip:
                    sel = valid
                else:
                    perm = torch.randperm(n_valid, generator=gen_cpu)[: self.fk_frames_per_clip]
                    sel = valid[perm]
            cnt = int(sel.numel())
            b_list.append(torch.full((cnt,), b, dtype=torch.long))
            t_list.append(sel)
            counts.append(cnt)

        if not b_list:
            empty = torch.empty(0, dtype=torch.long, device=mask.device)
            return empty, empty, counts
        return (
            torch.cat(b_list).to(device=mask.device, non_blocking=True),
            torch.cat(t_list).to(device=mask.device, non_blocking=True),
            counts,
        )

    def compute_fk_losses_from_joints(
        self,
        pred_joints: Tensor,
        pred_lhand: Tensor,
        pred_rhand: Tensor,
        gt_joints: Tensor,
        gt_lhand: Tensor,
        gt_rhand: Tensor,
        clip_counts: Sequence[int],
    ) -> dict[str, Tensor]:
        """Compute L_B, L_H, L_C, L_P from packed [M, ...] FK outputs grouped by clip_counts."""
        device = pred_joints.device
        zero = pred_joints.new_zeros((), dtype=torch.float32)
        if pred_joints.shape[0] == 0:
            return {"l_body": zero, "l_hand": zero, "l_wrist": zero, "l_palm": zero}

        # L_B: 12 upper body joints relative to pelvis (joint 0), scaled by 0.10 m
        ub = self.upper_body_idx.to(device=device)
        p_body = pred_joints[:, ub] - pred_joints[:, PELVIS_JOINT_IDX : PELVIS_JOINT_IDX + 1]
        g_body = gt_joints[:, ub] - gt_joints[:, PELVIS_JOINT_IDX : PELVIS_JOINT_IDX + 1]
        err_b = _safe_l2(p_body - g_body).mean(dim=-1) / 0.10  # [M]

        # L_H: 21 hand points relative to wrist (index 0), fingertips weighted 2x, scaled by 0.03 m
        hw = self.hand_joint_weights.to(device=device)
        hw_sum = hw.sum()
        p_lh = pred_lhand - pred_lhand[:, HAND_WRIST_IDX : HAND_WRIST_IDX + 1]
        g_lh = gt_lhand - gt_lhand[:, HAND_WRIST_IDX : HAND_WRIST_IDX + 1]
        p_rh = pred_rhand - pred_rhand[:, HAND_WRIST_IDX : HAND_WRIST_IDX + 1]
        g_rh = gt_rhand - gt_rhand[:, HAND_WRIST_IDX : HAND_WRIST_IDX + 1]
        err_lh = (_safe_l2(p_lh - g_lh) * hw).sum(dim=-1) / (hw_sum * 0.03)
        err_rh = (_safe_l2(p_rh - g_rh) * hw).sum(dim=-1) / (hw_sum * 0.03)
        err_h = 0.5 * (err_lh + err_rh)  # [M]

        # L_C: 15-dim wrist relations [lw-neck, rw-neck, lw-rw, lw-nose, rw-nose], L1 / 0.10 m
        def _wrist_vec(j: Tensor) -> Tensor:
            lw = j[:, LWRIST_JOINT_IDX]
            rw = j[:, RWRIST_JOINT_IDX]
            neck = j[:, NECK_JOINT_IDX]
            nose = j[:, NOSE_JOINT_IDX]
            return torch.cat([lw - neck, rw - neck, lw - rw, lw - nose, rw - nose], dim=-1)

        err_c = (_wrist_vec(pred_joints) - _wrist_vec(gt_joints)).abs().mean(dim=-1) / 0.10  # [M]

        # L_P: 1 - cos between palm normals (wrist->index_MCP) x (wrist->pinky_MCP), same order
        def _palm_loss(p_hand: Tensor, g_hand: Tensor) -> tuple[Tensor, Tensor]:
            p_n = torch.linalg.cross(
                p_hand[:, HAND_INDEX_MCP_IDX] - p_hand[:, HAND_WRIST_IDX],
                p_hand[:, HAND_PINKY_MCP_IDX] - p_hand[:, HAND_WRIST_IDX],
                dim=-1,
            )
            g_n = torch.linalg.cross(
                g_hand[:, HAND_INDEX_MCP_IDX] - g_hand[:, HAND_WRIST_IDX],
                g_hand[:, HAND_PINKY_MCP_IDX] - g_hand[:, HAND_WRIST_IDX],
                dim=-1,
            )
            g_norm = g_n.norm(dim=-1)
            valid = g_norm >= 1e-6
            p_unit = p_n / p_n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            g_unit = g_n / g_norm.unsqueeze(-1).clamp_min(1e-8)
            cos_sim = (p_unit * g_unit).sum(dim=-1).clamp(-1.0, 1.0)
            return 1.0 - cos_sim, valid

        err_pl, val_pl = _palm_loss(pred_lhand, gt_lhand)
        err_pr, val_pr = _palm_loss(pred_rhand, gt_rhand)

        # Average per clip first, then across clips
        b_list, h_list, c_list, p_list = [], [], [], []
        offset = 0
        for cnt in clip_counts:
            if cnt == 0:
                continue
            sl = slice(offset, offset + cnt)
            offset += cnt
            b_list.append(err_b[sl].mean())
            h_list.append(err_h[sl].mean())
            c_list.append(err_c[sl].mean())

            pl_clip = err_pl[sl][val_pl[sl]]
            pr_clip = err_pr[sl][val_pr[sl]]
            parts_p = []
            if pl_clip.numel() > 0:
                parts_p.append(pl_clip.mean())
            if pr_clip.numel() > 0:
                parts_p.append(pr_clip.mean())
            if parts_p:
                p_list.append(torch.stack(parts_p).mean())

        l_body = torch.stack(b_list).mean() if b_list else zero
        l_hand = torch.stack(h_list).mean() if h_list else zero
        l_wrist = torch.stack(c_list).mean() if c_list else zero
        l_palm = torch.stack(p_list).mean() if p_list else zero
        return {"l_body": l_body, "l_hand": l_hand, "l_wrist": l_wrist, "l_palm": l_palm}

    def forward(
        self,
        pred_norm: Tensor,
        target_norm: Tensor,
        mask: Tensor,
        *,
        all_fk_frames: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        device_type = pred_norm.device.type if pred_norm.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            pred_f = pred_norm.float()
            targ_f = target_norm.float()
            m = mask.to(torch.bool)

            par = parameter_loss(
                pred_f,
                targ_f,
                m,
                region_weights=self.regions,
                beta=self.smooth_l1_beta,
                delta_weight=self.delta_weight,
                accel_weight=self.accel_weight,
            )

            lh_mean = self.fk.left_hand_mean if self.fk is not None else None
            rh_mean = self.fk.right_hand_mean if self.fk is not None else None
            l_rot = (
                chordal_rotation_loss(
                    pred_f,
                    targ_f,
                    m,
                    self.mean,
                    self.std,
                    left_hand_mean=lh_mean,
                    right_hand_mean=rh_mean,
                )
                if self.chordal_weight > 0.0
                else pred_f.new_zeros(())
            )

            use_fk = (
                self.fk is not None
                and (
                    self.body_fk_weight > 0.0
                    or self.hand_fk_weight > 0.0
                    or self.wrist_rel_weight > 0.0
                    or self.palm_normal_weight > 0.0
                )
            )
            if use_fk:
                b_idx, t_idx, counts = self._select_fk_frames(
                    m, all_frames=all_fk_frames, generator=generator
                )
                if b_idx.numel() > 0:
                    p_cat = pred_f[b_idx, t_idx]
                    t_cat = targ_f[b_idx, t_idx]
                    fk_fn = getattr(self.fk, "forward_sparse", self.fk)
                    p_j, p_lh, p_rh = fk_fn(p_cat, normalised=True, chunk=self.fk_chunk)
                    with torch.no_grad():
                        g_j, g_lh, g_rh = fk_fn(t_cat, normalised=True, chunk=self.fk_chunk)
                    fk_losses = self.compute_fk_losses_from_joints(
                        p_j, p_lh, p_rh, g_j, g_lh, g_rh, counts
                    )
                else:
                    zero = pred_f.new_zeros(())
                    fk_losses = {"l_body": zero, "l_hand": zero, "l_wrist": zero, "l_palm": zero}
            else:
                zero = pred_f.new_zeros(())
                fk_losses = {"l_body": zero, "l_hand": zero, "l_wrist": zero, "l_palm": zero}

            total = (
                par["l_par"]
                + self.chordal_weight * l_rot
                + self.body_fk_weight * fk_losses["l_body"]
                + self.hand_fk_weight * fk_losses["l_hand"]
                + self.wrist_rel_weight * fk_losses["l_wrist"]
                + self.palm_normal_weight * fk_losses["l_palm"]
            )
            return {
                "loss": total,
                "l_rec": total,
                **par,
                "l_rot": l_rot,
                **fk_losses,
            }
