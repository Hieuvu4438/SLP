"""Group-wise interpolation for a joint, text-conditioned velocity field."""

from __future__ import annotations

import torch
from torch import Tensor

FINGER_CHANNELS = slice(30, 120)


def schedule(time: Tensor, shift: float) -> tuple[Tensor, Tensor]:
    """Return progress and derivatives, ordered body/nonmanual then fingers."""
    signs = time.new_tensor([shift, -shift])
    t = time[:, None]
    return t + signs * t * (1 - t), 1 + signs * (1 - 2 * t)


def broadcast_parts(part_values: Tensor, state: Tensor) -> Tensor:
    """Broadcast a pair of scalars onto the 133D SOKE layout."""
    group = torch.zeros(state.size(-1), device=state.device, dtype=torch.long)
    group[FINGER_CHANNELS] = 1
    return part_values.to(state)[:, None, group]


def joint_path(clean: Tensor, noise: Tensor, part_progress: Tensor) -> Tensor:
    p = broadcast_parts(part_progress, clean)
    return torch.lerp(noise, clean, p)


def endpoint_step(state: Tensor, endpoint: Tensor, progress: Tensor, next_progress: Tensor) -> Tensor:
    """Integrate each group's affine path while holding its predicted endpoint fixed."""
    weight = (next_progress - progress) / (1 - progress).clamp_min(1e-7)
    return torch.lerp(state, endpoint, broadcast_parts(weight, state))
