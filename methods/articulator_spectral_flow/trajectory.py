"""Low-frequency manual trajectory alignment on the physical rotation columns."""

import torch
from torch import Tensor

from .representation import PART_CHANNELS
from .spectral import SpectralGrid

MANUAL_GROUPS = PART_CHANNELS[3:7]
MIN_ACTIVITY = .02


def centered_lowpass(x: Tensor, grid: SpectralGrid) -> Tensor:
    """Remove DC and frequencies above cutoff from the valid clip interval."""
    x = x.masked_fill(~grid.mask[..., None], 0)
    centered = x - x.sum(1, keepdim=True) / grid.lengths[:, None, None]
    centered = centered.masked_fill(~grid.mask[..., None], 0)
    _, high = grid.split(centered)
    return centered - high


def trajectory_alignment(predicted: Tensor, reference: Tensor, grid: SpectralGrid,
                         flow_time: Tensor, conditioned: Tensor) -> Tensor:
    """Match temporal direction without rewarding amplitude shrinkage."""
    start, stop = MANUAL_GROUPS[0][0], MANUAL_GROUPS[-1][-1] + 1
    pred = centered_lowpass(predicted[..., start:stop], grid)
    ref = centered_lowpass(reference[..., start:stop], grid)
    errors = []
    active = []
    for group in MANUAL_GROUPS:
        part = slice(group[0] - start, group[-1] - start + 1)
        x, y = pred[..., part], ref[..., part]
        count = grid.lengths * len(group)
        covariance = (x * y).sum((1, 2)) / count
        x_var = x.square().sum((1, 2)) / count
        y_var = y.square().sum((1, 2)) / count
        rms_product = (x_var.clamp_min(MIN_ACTIVITY**2) * y_var.clamp_min(MIN_ACTIVITY**2)).sqrt()
        errors.append(1 - (covariance / rms_product).clamp(-1, 1))
        active.append(y_var >= MIN_ACTIVITY**2)
    valid = torch.stack(active, dim=1) & conditioned[:, None]
    weight = (4 * flow_time.float() * (1 - flow_time.float()))[:, None]
    loss = torch.stack(errors, dim=1) * weight
    return loss.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
