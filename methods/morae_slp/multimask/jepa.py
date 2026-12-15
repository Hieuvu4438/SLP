"""Time-varying Multi-Mask Sign-JEPA for MoRAE V3 with strict velocity dependency closure.

Extends ``core.jepa.SignJEPA`` without changing any parameter names, shapes or checkpoint
format (``JEPA_VERSION = 1``), so trained ``jepa.pt`` weights drop straight into MoRAE V3's
Stage 2 compact autoencoder and Stage 3 latent flow.

Key difference from ``core.jepa.SignJEPA``:
* Accepts both legacy whole-trajectory ``[B, 42]`` masks and time-varying ``[B, T, 42]`` masks.
* Applies strict **velocity dependency closure** when ``input_velocity=True``:
  ``v_t = x_t - x_{t-1}`` is masked whenever ``x_t`` OR ``x_{t-1}`` is masked (or padded/invalid);
  ``v_0 = 0`` follows ``x_0``. Mutating any hidden pose value therefore has zero effect on either
  pose or velocity inputs seen by the online encoder.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ..core.data import N_GROUPS, POSE_DIM, valid_frames
from ..core.jepa import SignJEPA
from ..core.layers import masked_mean


def velocity_closure(group_mask: Tensor, valid: Tensor) -> Tensor:
    """Group-level velocity mask ``[B, T, 42]``: hide ``v_t`` if ``x_t`` or ``x_{t-1}`` is hidden/invalid."""
    bad = group_mask | ~valid.unsqueeze(-1)
    vel_mask = bad.clone()
    if vel_mask.shape[1] > 1:
        vel_mask[:, 1:] |= bad[:, :-1]
    return vel_mask & valid.unsqueeze(-1)


class MultiMaskSignJEPA(SignJEPA):
    """MoRAE V3 Sign-JEPA supporting time-varying ``[B, T, 42]`` masks with velocity closure."""

    def channel_mask_temporal(self, group_mask: Tensor, valid: Tensor) -> Tensor:
        """``[B, T, 42]`` (or ``[B, 42]``) group mask -> ``[B, T, C]`` channel mask with velocity closure."""
        b, t = valid.shape
        device = self.members.device
        valid_d = valid.to(device)
        if group_mask.ndim == 2:
            if group_mask.shape != (b, N_GROUPS):
                raise ValueError(f"Expected [{b}, {N_GROUPS}] group mask, got {tuple(group_mask.shape)}")
            gm = group_mask.to(device)[:, None, :].expand(b, t, N_GROUPS)
        elif group_mask.ndim == 3:
            if group_mask.shape != (b, t, N_GROUPS):
                raise ValueError(f"Expected [{b}, {t}, {N_GROUPS}] group mask, got {tuple(group_mask.shape)}")
            gm = group_mask.to(device)
        else:
            raise ValueError(f"group_mask must be 2D or 3D, got shape {tuple(group_mask.shape)}")

        gm = gm.bool() & valid_d.unsqueeze(-1)
        pose_members = self.members[:, :POSE_DIM].float()
        pose_cm = (gm.float() @ pose_members) > 0
        if not self.input_velocity:
            return pose_cm
        vel_gm = velocity_closure(gm, valid_d)
        vel_cm = (vel_gm.float() @ pose_members) > 0
        return torch.cat([pose_cm, vel_cm], dim=-1)

    def masked_inputs(self, u: Tensor, group_mask: Tensor, valid: Tensor | None = None) -> Tensor:
        if group_mask.ndim == 2 and valid is None:
            return super().masked_inputs(u, group_mask)
        if valid is None:
            valid = torch.ones(u.shape[:2], dtype=torch.bool, device=u.device)
        cm = self.channel_mask_temporal(group_mask, valid).to(u.device)
        out = torch.where(cm, self.mask_value.to(u.dtype), u)
        return out * valid.unsqueeze(-1)

    def loss(self, poses: Tensor, lengths: Tensor, group_mask: Tensor) -> dict[str, Tensor]:
        valid = valid_frames(lengths, poses.shape[1])
        u = self.inputs(poses, lengths)
        masked = self.masked_inputs(u, group_mask, valid)
        h, _ = self.online(masked, valid)
        predicted = self.predictor(h, valid)
        with torch.no_grad():
            self.teacher.eval()
            target, _ = self.teacher(u, valid)
            target = F.layer_norm(target.float(), (target.shape[-1],))
        error = F.smooth_l1_loss(predicted.float(), target, reduction="none")
        loss = masked_mean(error, valid)
        values = target[valid]
        spread = values.std(0).mean() if len(values) > 1 else target.new_zeros(())
        if group_mask.ndim == 3:
            gm_valid = group_mask.to(valid.device).bool() & valid.unsqueeze(-1)
            avg_groups = gm_valid.float().sum(dim=(1, 2)) / valid.float().sum(dim=1).clamp_min(1)
            masked_groups = avg_groups.mean().detach()
        else:
            masked_groups = group_mask.float().sum(1).mean().detach()
        return {"loss": loss, "target_std": spread.detach(), "masked_groups": masked_groups}
