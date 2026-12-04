"""Two-step hand rollout supervision and reference-aligned hand geometry."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def midpoint(source: Tensor, first: Tensor, target: Tensor, mode: str) -> Tensor:
    """Return the halfway state while controlling its provenance and gradient."""
    if mode == "interpolation":
        endpoint = target
    elif mode == "detached":
        endpoint = first.detach()
    elif mode == "rollout":
        endpoint = first
    else:
        raise ValueError(f"Unknown halfway state source: {mode}")
    return source.lerp(endpoint, .5)


def aligned_hand_mse(predicted: Tensor, target: Tensor) -> Tensor:
    """Per-hand similarity-aligned MSE, with an optimal proper rotation and scale."""
    left = predicted - predicted.mean(dim=-2, keepdim=True)
    right = target - target.mean(dim=-2, keepdim=True)
    # The transform minimizes this squared error. Treating it as constant when
    # differentiating the minimum avoids the SVD gradient at repeated singular values.
    with torch.no_grad():
        u, s, vh = torch.linalg.svd(left.transpose(-1, -2) @ right)
        parity = torch.linalg.det(u @ vh).sign()
        sign = torch.stack((torch.ones_like(parity), torch.ones_like(parity), parity), dim=-1)
        rotation = (u * sign[..., None, :]) @ vh
        scale = (s * sign).sum(-1) / left.square().sum(dim=(-2, -1)).clamp_min(1e-12)
    return (scale[..., None, None] * (left @ rotation) - right).square().sum(-1).mean(-1)


def reference_score(primary: Tensor, alternate: Tensor | None, temperature: float) -> Tensor:
    """Anchor to the observed reference and allow a second complete realization."""
    if alternate is None:
        return primary.mean()
    errors = torch.stack((primary, alternate), dim=-1)
    closest = -temperature * (torch.logsumexp(-errors / temperature, dim=-1) - math.log(2))
    return (.5 * (primary + closest)).mean()


def match_phase(alternate: Tensor, reference_bounds: Tensor, alternate_bounds: Tensor, frames: Tensor) -> Tensor:
    """Sample another signer at the same phase within each annotated occurrence."""
    sample_phase = (frames.to(reference_bounds.dtype) + .5) / alternate.shape[1]
    phase = sample_phase[None].expand(len(alternate), -1).contiguous()
    which = torch.searchsorted(reference_bounds.contiguous(), phase, right=True) - 1
    a, b = (reference_bounds.gather(1, j) for j in (which, which + 1))
    relative = (phase - a) / (b - a).clamp_min(1e-8)
    x, y = (alternate_bounds.gather(1, j) for j in (which, which + 1))
    index = (x.lerp(y, relative) * alternate.shape[1] - .5).clamp(0., alternate.shape[1] - 1)
    low = index.floor().long()
    high = (low + 1).clamp(max=alternate.shape[1] - 1)
    batch = torch.arange(len(alternate), device=alternate.device)[:, None]
    left = alternate[batch, low].to(index.dtype)
    right = alternate[batch, high].to(index.dtype)
    return left.lerp(right, (index - low)[..., None])
