"""Conditional flow paths driven by observed shared re-timings."""

from __future__ import annotations

import torch
from torch import Tensor


def retimed_training_pair(
    target: Tensor,
    noise: Tensor,
    time: Tensor,
    warp: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return the path and its tangent, with Gaussian and data endpoints.

    Target and noise have shape [batch, frames, features]. Warp maps the
    uniform physical-time grid to target time in [0, 1] and is fixed for
    each sampled training tuple. The derivative is piecewise exact for
    linear interpolation; interior knots use the right-hand interpolant.
    """
    grid = torch.linspace(0, 1, target.shape[1], dtype=target.dtype, device=target.device)
    tau = time.to(target.dtype)[:, None]
    delta = warp.to(target) - grid
    schedule = (1 - tau.square()).square()
    schedule_velocity = -4 * tau * (1 - tau.square())
    lengths = target.shape[1] - 1
    coordinate = (grid + schedule * delta).clamp(0, 1) * lengths
    left = coordinate.floor().long().clamp(max=lengths - 1)
    rows = torch.arange(len(target), device=target.device)[:, None]
    start, end = target[rows, left], target[rows, left + 1]
    slope = end - start
    value = start + (coordinate - left).unsqueeze(-1) * slope
    value_velocity = (schedule_velocity * delta * lengths).unsqueeze(-1) * slope

    # Keep exactly the original data sample on the terminal grid, even
    # when the floating-point round-trip used for indices rounds a knot.
    value = torch.where((tau == 1).unsqueeze(-1), target, value)
    tau = tau.unsqueeze(-1)
    return (1 - tau) * noise + tau * value, value - noise + tau * value_velocity
