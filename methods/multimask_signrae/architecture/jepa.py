"""Sign-JEPA with temporal group masking (R0/R0N/R1) and Joint-Time JEPA (R2).

Key correctness guarantees (04_SSL_SLP_MultiMask_Integration.md §3, §7.3):
- Velocity endpoint leakage prevention: delta[t] = pose[t] - pose[t-1] is masked whenever
  EITHER pose[t] OR pose[t-1] is hidden (vm[:, 1:] |= pm[:, :-1]). Mutating any hidden
  pose slot produces bit-identical masked online inputs.
- Neutral face policy: in manual_only mode, face groups (40, 41) are never masked and
  carry constant normalized raw-zero values with zero velocity.
- Supports all_frames (R1 default), hidden_frames, and hidden_frames_aux target objectives.
- R2 JointTimeEncoder operates on 40-joint rot6d patches [B, K, 40, 192] with no velocity
  leakage and strict pre-projection sanitization.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..data_and_masking.data import (
    MANUAL_PART_GROUPS,
    N_GROUPS,
    N_MANUAL_GROUPS,
    POSE_DIM,
    pose_group_channel_matrix,
    valid_frames,
    with_velocity,
)
from ..data_and_masking.layers import JointTimeStack, SafeGraphAttention, Transformer, init_weights, masked_mean, sinusoidal_table

ARCH_KEYS = (
    "width",
    "depth",
    "heads",
    "pred_width",
    "pred_depth",
    "pred_heads",
    "mlp_ratio",
    "input_velocity",
    "feature_layers",
    "manual_only",
    "target_mode",
    "visible_aux_weight",
)

LEGACY_ARCH_KEYS = (
    "width",
    "depth",
    "heads",
    "pred_width",
    "pred_depth",
    "pred_heads",
    "mlp_ratio",
    "input_velocity",
    "feature_layers",
)

JOINT_TIME_ARCH_KEYS = (
    "patch",
    "width",
    "heads",
    "local_blocks",
    "global_blocks",
    "local_window",
    "relative_limit",
    "mlp_ratio",
    "dropout",
    "pred_width",
    "pred_depth",
    "pred_heads",
)


class FrameEncoder(nn.Module):
    """One token per frame -> RoPE Transformer. Returns (final normed output, block outputs)."""

    def __init__(self, in_dim: int, width: int, depth: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.embed = nn.Linear(in_dim, width)
        self.transformer = Transformer(width, depth, heads, mlp_ratio, rope=True)
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(self, u: Tensor, valid: Tensor) -> tuple[Tensor, list[Tensor]]:
        hidden = self.transformer(self.embed(u), valid)
        return self.norm(hidden[-1]), hidden


def frame_features(hidden: list[Tensor], layers: int) -> Tensor:
    """Generative features: LN(sum of the last ``layers`` block outputs), no affine, FP32 sum."""
    total = torch.stack([h.float() for h in hidden[-layers:]]).sum(0)
    return F.layer_norm(total, (total.shape[-1],))


class Predictor(nn.Module):
    def __init__(self, width: int, pred_width: int, depth: int, heads: int,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.inp = nn.Linear(width, pred_width)
        self.transformer = Transformer(pred_width, depth, heads, mlp_ratio, rope=True)
        self.norm = nn.LayerNorm(pred_width)
        self.out = nn.Linear(pred_width, width)

    def forward(self, h: Tensor, valid: Tensor) -> Tensor:
        return self.out(self.norm(self.transformer(self.inp(h), valid)[-1]))


class SignJEPA(nn.Module):
    """Frame-level Sign-JEPA supporting legacy [B,42] and temporal [B,T,42] group masks."""

    def __init__(self, width: int = 768, depth: int = 8, heads: int = 12,
                 pred_width: int = 384, pred_depth: int = 6, pred_heads: int = 6,
                 mlp_ratio: float = 4.0, input_velocity: bool = True, feature_layers: int = 4,
                 manual_only: bool = True, target_mode: str = "all_frames",
                 visible_aux_weight: float = 0.1):
        super().__init__()
        if not 1 <= feature_layers <= depth:
            raise ValueError("feature_layers must be between 1 and encoder depth")
        if not input_velocity:
            raise ValueError("SignRAE frame encoder requires pose velocities")
        if target_mode not in ("all_frames", "hidden_frames", "hidden_frames_aux"):
            raise ValueError(f"Unsupported target_mode {target_mode!r}")

        self.width = width
        self.depth = depth
        self.heads = heads
        self.mlp_ratio = mlp_ratio
        self.input_velocity = input_velocity
        self.feature_layers = feature_layers
        self.manual_only = bool(manual_only)
        self.target_mode = target_mode
        self.visible_aux_weight = float(visible_aux_weight)
        self.in_dim = 2 * POSE_DIM

        self.online = FrameEncoder(self.in_dim, width, depth, heads, mlp_ratio)
        self.predictor = Predictor(width, pred_width, pred_depth, pred_heads, mlp_ratio)
        init_weights(self.online)
        init_weights(self.predictor)
        self.mask_value = nn.Parameter(torch.zeros(self.in_dim))
        nn.init.trunc_normal_(self.mask_value, std=0.02)
        self.teacher = copy.deepcopy(self.online).requires_grad_(False)
        self.teacher.eval()
        self.register_buffer("pose_members", pose_group_channel_matrix(), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def normalize_group_mask(self, group_mask: Tensor, t_len: int, valid: Tensor) -> Tensor:
        """Convert [B, 42] or [B, T, 42] boolean mask to valid-scoped [B, T, 42]."""
        if group_mask.shape[-1] != N_GROUPS:
            raise ValueError(f"group mask must have {N_GROUPS} groups, got {group_mask.shape}")
        gm = group_mask.to(device=valid.device, dtype=torch.bool)
        if gm.ndim == 2:
            gm = gm[:, None, :].expand(-1, t_len, -1)
        elif gm.ndim == 3:
            if gm.shape[1] != t_len:
                raise ValueError(f"group mask time dim {gm.shape[1]} != pose time dim {t_len}")
        else:
            raise ValueError(f"group mask must be 2D or 3D, got shape {gm.shape}")
        gm = gm & valid[..., None]
        if self.manual_only:
            gm = gm.clone()
            gm[..., N_MANUAL_GROUPS:] = False
        return gm

    def channel_mask(self, group_mask: Tensor, valid: Tensor) -> Tensor:
        """[B, T, 42] group mask -> leakage-free [B, T, 266] pose+velocity channel mask.

        Crucially, delta[t] = pose[t] - pose[t-1] is hidden whenever pose[t] OR pose[t-1]
        is hidden, preventing backward/forward endpoint leakage into the online encoder.
        """
        t_len = valid.shape[1]
        gm = self.normalize_group_mask(group_mask, t_len, valid)
        # FP32 matmul avoids boolean matmul backend limitations.
        pm = (gm.float() @ self.pose_members.float()) > 0.0  # [B, T, 133]
        vm = pm.clone()
        if t_len > 1:
            vm[:, 1:] = vm[:, 1:] | pm[:, :-1]
        vm[:, 0] = pm[:, 0]
        return torch.cat([pm, vm], dim=-1)  # [B, T, 266]

    def masked_inputs(self, u: Tensor, group_mask: Tensor,
                      lengths: Tensor | None = None) -> Tensor:
        """Apply leakage-free pose & velocity mask to u=[pose, delta] [B, T, 266]."""
        b, t_len, _ = u.shape
        if lengths is None:
            valid = torch.ones((b, t_len), dtype=torch.bool, device=u.device)
        else:
            valid = valid_frames(lengths, t_len)
        cm = self.channel_mask(group_mask, valid)
        masked = torch.where(cm, self.mask_value.to(u.dtype), u)
        return masked * valid[..., None]

    def loss(self, poses: Tensor, lengths: Tensor, group_mask: Tensor, *,
             target_mode: str | None = None,
             compute_shuffle_gap: bool = False) -> dict[str, Tensor]:
        mode = target_mode or self.target_mode
        valid = valid_frames(lengths, poses.shape[1])
        gm = self.normalize_group_mask(group_mask, poses.shape[1], valid)
        u = with_velocity(poses, lengths)
        masked_u = self.masked_inputs(u, gm, lengths)

        h, _ = self.online(masked_u, valid)
        predicted = self.predictor(h, valid)
        with torch.no_grad():
            self.teacher.eval()
            target, _ = self.teacher(u, valid)
            target = F.layer_norm(target.float(), (target.shape[-1],))

        error = F.smooth_l1_loss(predicted.float(), target, reduction="none")
        n_active = N_MANUAL_GROUPS if self.manual_only else N_GROUPS
        hidden_frame = valid & gm[..., :n_active].any(-1)

        if mode == "all_frames":
            loss = masked_mean(error, valid)
        elif mode == "hidden_frames":
            loss = masked_mean(error, hidden_frame if hidden_frame.any() else valid)
        elif mode == "hidden_frames_aux":
            loss_h = masked_mean(error, hidden_frame if hidden_frame.any() else valid)
            vis_frame = valid & ~hidden_frame
            if vis_frame.any() and self.visible_aux_weight > 0:
                loss = loss_h + self.visible_aux_weight * masked_mean(error, vis_frame)
            else:
                loss = loss_h
        else:
            raise ValueError(f"Unsupported target_mode {mode!r}")

        values = target[valid]
        spread = values.std(0).mean() if len(values) > 1 else target.new_zeros(())

        valid_count = valid.float().sum().clamp_min(1.0)
        masked_frame_frac = hidden_frame.float().sum() / valid_count
        manual_gm = gm[..., :N_MANUAL_GROUPS].float()
        total_slots = manual_gm.sum().clamp_min(1.0)
        body_frac = manual_gm[..., MANUAL_PART_GROUPS[0]].sum() / total_slots
        lhand_frac = manual_gm[..., MANUAL_PART_GROUPS[1]].sum() / total_slots
        rhand_frac = manual_gm[..., MANUAL_PART_GROUPS[2]].sum() / total_slots

        out: dict[str, Tensor] = {
            "loss": loss,
            "target_std": spread.detach(),
            "masked_groups": (gm.float().sum(-1) * valid).sum().detach() / valid_count.detach(),
            "masked_frame_fraction": masked_frame_frac.detach(),
            "body_target_fraction": body_frac.detach(),
            "lhand_target_fraction": lhand_frac.detach(),
            "rhand_target_fraction": rhand_frac.detach(),
            "target_slots": manual_gm.sum().detach(),
            "valid_frames": valid.float().sum().detach(),
        }

        if compute_shuffle_gap and len(poses) > 1:
            with torch.no_grad():
                perm = torch.roll(torch.arange(len(poses), device=poses.device), shifts=1)
                shuf_u = with_velocity(poses[perm], lengths[perm])
                # Truncate or pad to match target T so shuffled context aligns safely.
                shuf_valid = valid_frames(lengths[perm], poses.shape[1])
                shuf_gm = gm & shuf_valid[..., None]
                shuf_h, _ = self.online(self.masked_inputs(shuf_u, shuf_gm, lengths[perm]), shuf_valid)
                shuf_pred = self.predictor(shuf_h, shuf_valid)
                both = valid & shuf_valid
                eval_mask = (both & hidden_frame) if (mode != "all_frames" and (both & hidden_frame).any()) else both
                shuf_err = F.smooth_l1_loss(shuf_pred.float(), target, reduction="none")
                shuf_loss = masked_mean(shuf_err, eval_mask)
                ref_loss = masked_mean(error.detach(), eval_mask)
                const_pred = target[valid].mean(0, keepdim=True).expand_as(target)
                const_loss = masked_mean(F.smooth_l1_loss(const_pred, target, reduction="none"), eval_mask)
                out["shuffle_loss"] = shuf_loss.detach()
                out["shuffle_gap"] = (shuf_loss - ref_loss).detach()
                out["constant_loss"] = const_loss.detach()
                out["norm_shuffle_gap"] = (
                    (shuf_loss - ref_loss) / const_loss.clamp_min(1e-6)
                ).detach()
        return out

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        online = [p.detach() for p in self.online.parameters()]
        teacher = list(self.teacher.parameters())
        torch._foreach_mul_(teacher, momentum)
        torch._foreach_add_(teacher, online, alpha=1.0 - momentum)


def teacher_momentum(step: int, total: int, start: float, end: float = 1.0) -> float:
    """Linear EMA momentum schedule from start to end over the full planned horizon (I-JEPA)."""
    return start + (end - start) * min(1.0, step / max(1, total))


# --------------------------------------------------------------------------- R2 Joint-Time Encoder
class JointTimePositions(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.joint = nn.Embedding(N_MANUAL_GROUPS, width)
        self.part = nn.Embedding(3, width)
        self.register_buffer(
            "part_ids",
            torch.tensor([0] * 10 + [1] * 15 + [2] * 15, dtype=torch.long),
            persistent=False,
        )

    def forward(self, k: int) -> Tensor:
        joint = self.joint.weight + self.part(self.part_ids)  # [40, D]
        time = sinusoidal_table(k, joint.shape[-1]).to(device=joint.device, dtype=joint.dtype)
        return time[:, None, :] + joint[None, :, :]  # [K, 40, D]


class Standardizer(nn.Module):
    """Per-joint rot6d train-only normalizer with std floor 1e-3 (04 §1.1, §7.5)."""

    def __init__(self, shape: tuple[int, ...] = (N_MANUAL_GROUPS, 6)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("std", torch.ones(shape))
        self.register_buffer("varying", torch.ones(shape, dtype=torch.bool))

    def forward(self, value: Tensor) -> Tensor:
        return ((value - self.mean) / self.std).masked_fill(~self.varying, 0.0)

    def inverse(self, value: Tensor) -> Tensor:
        return value.masked_fill(~self.varying, 0.0) * self.std + self.mean

    @torch.no_grad()
    def fit(self, observations, floor: float = 1e-3) -> None:
        dev = self.mean.device
        total = torch.zeros_like(self.mean, dtype=torch.float64, device=dev)
        squares = torch.zeros_like(total)
        count = torch.zeros_like(total[..., :1])
        for x, mask in observations:
            mask = mask.to(device=dev, dtype=torch.bool)
            x = x.to(device=dev, dtype=torch.float64).masked_fill(~mask[..., None], 0.0)
            axes = tuple(range(x.ndim - self.mean.ndim))
            total += x.sum(axes)
            squares += x.square().sum(axes)
            count += mask[..., None].sum(axes)
        if not (count > 0).all():
            raise ValueError("Standardizer requires observations in every joint")
        mean = total / count
        std = (squares / count - mean.square()).clamp_min(0.0).sqrt()
        self.mean.copy_(mean.float())
        self.std.copy_(std.clamp_min(floor).float())
        self.varying.copy_(std > 1e-7)


def pad_to_patch(x: Tensor, patch: int, value: float | bool = 0.0) -> Tensor:
    t = x.shape[1]
    rem = t % patch
    if rem == 0:
        return x
    pad_t = patch - rem
    shape = (x.shape[0], pad_t, *x.shape[2:])
    fill = torch.full(shape, value, dtype=x.dtype, device=x.device)
    return torch.cat([x, fill], dim=1)


class JointTimeEncoder(nn.Module):
    """R2 40-joint rot6d patch encoder (04 §3, §7.5): [B,T,40,6] -> [B,K,40,192]."""

    def __init__(self, distances: Tensor, patch: int = 2, width: int = 192, heads: int = 6,
                 local_blocks: int = 2, global_blocks: int = 4, local_window: int = 8,
                 relative_limit: int = 64, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.patch = int(patch)
        self.width = int(width)
        self.body_stem = nn.Linear(8 * self.patch, width)
        self.hand_stem = nn.Linear(8 * self.patch, width)
        self.hidden_token = nn.Parameter(torch.zeros(width))
        self.missing_token = nn.Parameter(torch.zeros(width))
        self.positions = JointTimePositions(width)
        self.stack = JointTimeStack(
            distances=distances,
            width=width,
            heads=heads,
            dropout=dropout,
            local_blocks=local_blocks,
            global_blocks=global_blocks,
            local_window=local_window,
            relative_limit=relative_limit,
            mlp_ratio=mlp_ratio,
        )
        init_weights(self)
        nn.init.trunc_normal_(self.hidden_token, std=0.02)
        nn.init.trunc_normal_(self.missing_token, std=0.02)

    def forward(self, x: Tensor, available: Tensor, visible: Tensor, valid: Tensor) -> Tensor:
        """x: [B, T, 40, 6], available/visible: [B, T, 40] bool, valid: [B, T] bool -> [B, K, 40, D]."""
        p = self.patch
        x = pad_to_patch(x, p, 0.0)
        available = pad_to_patch(available, p, False)
        visible = pad_to_patch(visible, p, False)
        valid = pad_to_patch(valid, p, False)

        available = available & valid[..., None]
        visible = visible & available
        # Strict pre-projection sanitization: hidden/missing raw values zeroed before linear stem.
        safe = x.masked_fill(~visible[..., None], 0.0)
        safe = safe.unflatten(1, (-1, p)).transpose(2, 3).flatten(-2)  # [B, K, 40, 6*p]
        a = available.unflatten(1, (-1, p)).transpose(2, 3)  # [B, K, 40, p]
        o = visible.unflatten(1, (-1, p)).transpose(2, 3)  # [B, K, 40, p]

        stem = torch.cat((safe, o.to(safe.dtype), a.to(safe.dtype)), dim=-1)  # [B, K, 40, 8*p]
        h_body = self.body_stem(stem[:, :, :10])
        h_hands = self.hand_stem(stem[:, :, 10:])
        h = torch.cat((h_body, h_hands), dim=2)

        observed = a.any(-1)
        context = o.any(-1)
        h = torch.where((observed & ~context)[..., None], self.hidden_token.to(h.dtype), h)
        h = torch.where((~observed)[..., None], self.missing_token.to(h.dtype), h)
        h = h + self.positions(h.shape[1]).to(h.dtype)

        frame_patch_valid = valid.unflatten(1, (-1, p)).any(-1)
        real = frame_patch_valid[..., None].expand_as(observed)
        return self.stack(h.masked_fill(~real[..., None], 0.0), real)

    @torch.no_grad()
    def clean_features(self, rot6d_norm: Tensor, lengths: Tensor) -> Tensor:
        valid = valid_frames(lengths, rot6d_norm.shape[1])
        avail = valid[..., None].expand(-1, -1, N_MANUAL_GROUPS)
        return self.forward(rot6d_norm, avail, avail, valid)


class JointTimePredictor(nn.Module):
    """Lightweight joint-time predictor for R2 JEPA pretraining."""

    def __init__(self, width: int, pred_width: int = 192, depth: int = 4, heads: int = 6,
                 distances: Tensor | None = None, mlp_ratio: float = 4.0):
        super().__init__()
        self.inp = nn.Linear(width, pred_width)
        self.query_token = nn.Parameter(torch.zeros(pred_width))
        nn.init.trunc_normal_(self.query_token, std=0.02)
        self.positions = JointTimePositions(pred_width)
        if distances is None:
            distances = torch.ones((N_MANUAL_GROUPS, N_MANUAL_GROUPS), dtype=torch.long)
            distances.fill_diagonal_(0)
        self.stack = JointTimeStack(
            distances=distances,
            width=pred_width,
            heads=heads,
            dropout=0.0,
            local_blocks=1,
            global_blocks=max(1, depth - 1),
            mlp_ratio=mlp_ratio,
        )
        self.out = nn.Linear(pred_width, width)
        init_weights(self)

    def forward(self, context_h: Tensor, target_slots: Tensor, valid_patch: Tensor) -> Tensor:
        h = self.inp(context_h)
        q = self.query_token.to(h.dtype) + self.positions(h.shape[1]).to(h.dtype)
        h = torch.where(target_slots[..., None], q, h)
        return self.out(self.stack(h, valid_patch))


class JointTimeJEPA(nn.Module):
    """R2 Joint-Time JEPA (40-joint rot6d, patch=2) with EMA teacher and target-only SmoothL1."""

    def __init__(self, distances: Tensor, patch: int = 2, width: int = 192, heads: int = 6,
                 local_blocks: int = 2, global_blocks: int = 4, local_window: int = 8,
                 relative_limit: int = 64, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 pred_width: int = 192, pred_depth: int = 4, pred_heads: int = 6):
        super().__init__()
        self.patch = int(patch)
        self.width = int(width)
        self.online = JointTimeEncoder(
            distances=distances,
            patch=patch,
            width=width,
            heads=heads,
            local_blocks=local_blocks,
            global_blocks=global_blocks,
            local_window=local_window,
            relative_limit=relative_limit,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.predictor = JointTimePredictor(
            width=width,
            pred_width=pred_width,
            depth=pred_depth,
            heads=pred_heads,
            distances=distances,
            mlp_ratio=mlp_ratio,
        )
        self.teacher = copy.deepcopy(self.online).requires_grad_(False)
        self.teacher.eval()
        self.standardizer = Standardizer((N_MANUAL_GROUPS, 6))

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def loss(self, rot6d_norm: Tensor, lengths: Tensor, hidden_frame_mask: Tensor, *,
             compute_shuffle_gap: bool = False) -> dict[str, Tensor]:
        """hidden_frame_mask: [B, T, 40] or [B, T, 42] bool (True = hidden)."""
        b, t_len, _, _ = rot6d_norm.shape
        valid = valid_frames(lengths, t_len)
        avail = valid[..., None].expand(b, t_len, N_MANUAL_GROUPS)
        hidden = hidden_frame_mask[..., :N_MANUAL_GROUPS].to(device=rot6d_norm.device, dtype=torch.bool)
        hidden = hidden & avail
        visible = avail & ~hidden

        h_ctx = self.online(rot6d_norm, avail, visible, valid)
        p = self.patch
        a_p = pad_to_patch(avail, p, False).unflatten(1, (-1, p)).any(2)
        v_p = pad_to_patch(visible, p, False).unflatten(1, (-1, p)).any(2)
        target_p = a_p & ~v_p  # Query target patch iff >=1 valid hidden & 0 visible subframes
        valid_p = pad_to_patch(valid, p, False).unflatten(1, (-1, p)).any(-1)[..., None].expand_as(a_p)

        pred = self.predictor(h_ctx, target_p, valid_p)
        with torch.no_grad():
            self.teacher.eval()
            tgt = self.teacher(rot6d_norm, avail, avail, valid)
            tgt = F.layer_norm(tgt.float(), (tgt.shape[-1],))

        err = F.smooth_l1_loss(pred.float(), tgt, reduction="none")  # [B, K, 40, D]
        mask = target_p if target_p.any() else a_p
        # Per-part balanced mean across active parts (body / lhand / rhand, 04 §2.3).
        part_losses = []
        for sl in MANUAL_PART_GROUPS:
            pm = mask[..., sl]
            if pm.any():
                part_losses.append(masked_mean(err[..., sl, :], pm))
        loss = torch.stack(part_losses).mean() if part_losses else masked_mean(err, mask)
        vals = tgt[a_p]
        spread = vals.std(0).mean() if len(vals) > 1 else tgt.new_zeros(())
        out: dict[str, Tensor] = {
            "loss": loss,
            "target_std": spread.detach(),
            "target_slots": target_p.float().sum().detach(),
            "valid_frames": valid.float().sum().detach(),
            "body_target_fraction": (
                target_p[..., :10].float().sum() / target_p.float().sum().clamp_min(1.0)
            ).detach(),
        }
        if compute_shuffle_gap and b > 1:
            with torch.no_grad():
                perm = torch.roll(torch.arange(b, device=rot6d_norm.device), shifts=1)
                shuf_h = self.online(rot6d_norm[perm], avail[perm], visible[perm], valid[perm])
                shuf_pred = self.predictor(shuf_h, target_p, valid_p)
                shuf_err = F.smooth_l1_loss(shuf_pred.float(), tgt, reduction="none")
                shuf_loss = masked_mean(shuf_err, mask)
                ref_loss = masked_mean(err.detach(), mask)
                const_pred = tgt[a_p].mean(0, keepdim=True).expand_as(tgt)
                const_loss = masked_mean(F.smooth_l1_loss(const_pred, tgt, reduction="none"), mask)
                out["shuffle_loss"] = shuf_loss.detach()
                out["shuffle_gap"] = (shuf_loss - ref_loss).detach()
                out["constant_loss"] = const_loss.detach()
                out["norm_shuffle_gap"] = (
                    (shuf_loss - ref_loss) / const_loss.clamp_min(1e-6)
                ).detach()
        return out

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        online = [p.detach() for p in self.online.parameters()]
        teacher = list(self.teacher.parameters())
        torch._foreach_mul_(teacher, momentum)
        torch._foreach_add_(teacher, online, alpha=1.0 - momentum)


def default_manual_graph_distances() -> Tensor:
    """Exact 40x40 skeletal hop-distance matrix for the 40 manual SMPL-X joints."""
    # SMPL-X parent indices within the 40 manual joints (-1 connects to spine3 outside manual).
    # Body 0..9: 0=neck, 1=l_collar, 2=r_collar, 3=head, 4=l_sh, 5=r_sh, 6=l_el, 7=r_el, 8=l_wr, 9=r_wr
    parents = [-1] * N_MANUAL_GROUPS
    parents[3] = 0  # head -> neck
    parents[4] = 1  # l_shoulder -> l_collar
    parents[5] = 2  # r_shoulder -> r_collar
    parents[6] = 4  # l_elbow -> l_shoulder
    parents[7] = 5  # r_elbow -> r_shoulder
    parents[8] = 6  # l_wrist -> l_elbow
    parents[9] = 7  # r_wrist -> r_elbow
    # 5 left fingers (10..24) attach to left_wrist (8); 5 right fingers (25..39) to right_wrist (9)
    for side, wrist, base in ((0, 8, 10), (1, 9, 25)):
        for f in range(5):
            j0 = base + 3 * f
            parents[j0] = wrist
            parents[j0 + 1] = j0
            parents[j0 + 2] = j0 + 1
    # Neck, l_collar, r_collar all attach to spine3 (virtual root -1).
    paths: list[dict[int, int]] = []
    for j in range(N_MANUAL_GROUPS):
        path = {}
        cur = j
        dist = 0
        while cur >= 0:
            path[cur] = dist
            cur = parents[cur]
            dist += 1
        path[-1] = dist
        paths.append(path)
    mat = torch.zeros((N_MANUAL_GROUPS, N_MANUAL_GROUPS), dtype=torch.long)
    for i in range(N_MANUAL_GROUPS):
        for j in range(N_MANUAL_GROUPS):
            mat[i, j] = min(paths[i][k] + paths[j][k] for k in paths[i].keys() & paths[j].keys())
    return mat
