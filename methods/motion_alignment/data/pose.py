"""SOKE 133-D pose layout, part splitting/joining, deltas, masks, and normalization."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from slp.evaluation.smplx_fk import soke_stats

POSE_DIM = 133

# SOKE 133-D layout:
#   0:30   upper body axis-angle (10 joints x 3, SMPL-X body joints 12..21)
#  30:75   left hand axis-angle  (15 joints x 3)
#  75:120  right hand axis-angle (15 joints x 3)
# 120:123  jaw axis-angle        (1 joint x 3)
# 123:133  expression coeffs     (10 dims)
BODY_SLICE = slice(0, 30)
LHAND_SLICE = slice(30, 75)
RHAND_SLICE = slice(75, 120)
JAW_SLICE = slice(120, 123)
EXPR_SLICE = slice(123, 133)
FACE_SLICE = slice(120, 133)
ROTATION_SLICE = slice(0, 123)  # 41 axis-angle joints

BODY_PART_IDX: tuple[int, ...] = tuple(range(0, 30)) + tuple(range(120, 133))  # 43 dims
LHAND_PART_IDX: tuple[int, ...] = tuple(range(30, 75))  # 45 dims
RHAND_PART_IDX: tuple[int, ...] = tuple(range(75, 120))  # 45 dims

BODY_PART_DIM = len(BODY_PART_IDX)    # 43
LHAND_PART_DIM = len(LHAND_PART_IDX)  # 45
RHAND_PART_DIM = len(RHAND_PART_IDX)  # 45


def split_pose_parts(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Split [..., 133] pose into (body+face [..., 43], lhand [..., 45], rhand [..., 45])."""
    if x.shape[-1] != POSE_DIM:
        raise ValueError(f"Expected last dim {POSE_DIM}, got {x.shape[-1]}")
    x_body = torch.cat([x[..., BODY_SLICE], x[..., FACE_SLICE]], dim=-1)
    x_lhand = x[..., LHAND_SLICE]
    x_rhand = x[..., RHAND_SLICE]
    return x_body, x_lhand, x_rhand


def join_pose_parts(x_body: Tensor, x_lhand: Tensor, x_rhand: Tensor) -> Tensor:
    """Reassemble (body+face [..., 43], lhand [..., 45], rhand [..., 45]) -> [..., 133]."""
    if x_body.shape[-1] != BODY_PART_DIM:
        raise ValueError(f"Expected body dim {BODY_PART_DIM}, got {x_body.shape[-1]}")
    if x_lhand.shape[-1] != LHAND_PART_DIM:
        raise ValueError(f"Expected lhand dim {LHAND_PART_DIM}, got {x_lhand.shape[-1]}")
    if x_rhand.shape[-1] != RHAND_PART_DIM:
        raise ValueError(f"Expected rhand dim {RHAND_PART_DIM}, got {x_rhand.shape[-1]}")
    if not (x_body.shape[:-1] == x_lhand.shape[:-1] == x_rhand.shape[:-1]):
        raise ValueError(
            f"Leading shapes must match: {x_body.shape[:-1]}, {x_lhand.shape[:-1]}, {x_rhand.shape[:-1]}"
        )
    return torch.cat(
        [x_body[..., :30], x_lhand, x_rhand, x_body[..., 30:43]],
        dim=-1,
    )


def frame_deltas(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """First-order backward frame difference x[t] - x[t-1] with 0 at t=0 and on padded frames.

    Works on [T, C] or [B, T, C]. If ``mask`` ([T] or [B, T] bool) is provided,
    deltas are zeroed wherever frame t or frame t-1 is invalid.
    """
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [T, C] or 3D [B, T, C] tensor, got shape {tuple(x.shape)}")
    delta = torch.zeros_like(x)
    if x.shape[-2] > 1:
        delta[..., 1:, :] = x[..., 1:, :] - x[..., :-1, :]
    if mask is not None:
        m = mask.to(dtype=torch.bool)
        if m.shape != x.shape[:-1]:
            raise ValueError(f"Mask shape {tuple(m.shape)} does not match x leading {tuple(x.shape[:-1])}")
        valid_delta = m.clone()
        if m.shape[-1] > 1:
            valid_delta[..., 1:] = m[..., 1:] & m[..., :-1]
        delta = delta * valid_delta.unsqueeze(-1).to(delta.dtype)
    return delta


def append_deltas(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """Concatenate pose features with first-order frame deltas along the last dimension."""
    if mask is not None:
        m = mask.to(dtype=x.dtype).unsqueeze(-1)
        x_clean = x * m
    else:
        x_clean = x
    return torch.cat([x_clean, frame_deltas(x_clean, mask)], dim=-1)


def make_length_mask(lengths: Tensor, max_len: int | None = None) -> Tensor:
    """Return boolean prefix validity mask [B, T] where index < length."""
    if lengths.ndim != 1:
        raise ValueError(f"lengths must be 1-D, got shape {tuple(lengths.shape)}")
    t_max = int(lengths.max().item()) if max_len is None else int(max_len)
    positions = torch.arange(t_max, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


def downsample_mask(mask: Tensor, stride: int) -> Tensor:
    """Downsample a [B, T] (or [T]) boolean frame mask by integer stride -> [B, T // stride]."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if stride == 1:
        return mask.to(torch.bool)
    t = mask.shape[-1]
    if t % stride != 0:
        raise ValueError(f"Mask length {t} must be divisible by stride {stride}")
    return mask.to(torch.bool).reshape(*mask.shape[:-1], t // stride, stride).all(dim=-1)


def unnormalize_pose(x_norm: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Invert SOKE per-channel standardization: x_raw = x_norm * std + mean."""
    return x_norm * std.to(device=x_norm.device, dtype=x_norm.dtype) + mean.to(
        device=x_norm.device, dtype=x_norm.dtype
    )


def normalize_pose(x_raw: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Apply SOKE per-channel standardization: x_norm = (x_raw - mean) / std."""
    return (x_raw - mean.to(device=x_raw.device, dtype=x_raw.dtype)) / std.to(
        device=x_raw.device, dtype=x_raw.dtype
    )


def load_soke_stats_tensors(
    stats_dir: str | Path | None = None,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Load SOKE 133-D (mean, std) as torch tensors."""
    path = str(stats_dir) if stats_dir is not None else None
    mean_np, std_np = soke_stats(path)
    mean = torch.from_numpy(mean_np).to(device=device, dtype=dtype)
    std = torch.from_numpy(std_np).to(device=device, dtype=dtype)
    return mean, std
