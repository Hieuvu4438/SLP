"""Common improvement between two hand references in local coordinates."""

from __future__ import annotations

import torch
from torch import Tensor


def common_direction(first: Tensor, second: Tensor) -> Tensor:
    """Closest point to zero on the segment between two displacement vectors."""
    edge = first - second
    length = edge.square().sum(dim=-1, keepdim=True)
    fraction = -(second * edge).sum(dim=-1, keepdim=True) / length.clamp_min(1e-12)
    return torch.lerp(second, first, fraction.clamp(0., 1.))
