"""Orthogonal pose-band projections on the valid interval of each clip."""

import math

import torch
from torch import Tensor

from slp.temporal_tensors import valid_mask


class SpectralGrid:
    """A low-pass DCT subspace and its orthogonal complement.

    Low coefficients are represented on a shorter cosine grid in the network.
    Grid conversion is isometric, retaining all low coefficients.
    """

    def __init__(self, lengths: Tensor, frames: int, fps: Tensor, cutoff: float):
        self.lengths = lengths
        self.mask = valid_mask(lengths, frames)
        self.low_lengths = (2 * cutoff * lengths / fps).floor().long().add(1).minimum(lengths)
        width = int(self.low_lengths.max())
        self.low_mask = valid_mask(self.low_lengths, width)
        self.full_basis = self._basis(lengths, frames, width)
        self.low_basis = self._basis(self.low_lengths, width, width)

    def _basis(self, lengths: Tensor, extent: int, width: int) -> Tensor:
        i = torch.arange(extent, device=lengths.device, dtype=torch.float64)[None, :, None]
        k = torch.arange(width, device=lengths.device, dtype=torch.float64)[None, None, :]
        n = lengths[:, None, None].double()
        values = (2 / n).sqrt() * torch.cos(math.pi * (i + .5) * k / n)
        values = torch.where(k == 0, values * math.sqrt(.5), values)
        valid = (i < n) & (k < self.low_lengths[:, None, None])
        return values.masked_fill(~valid, 0).float()

    @staticmethod
    def _multiply(matrix: Tensor, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return (matrix @ x.float()).to(x.dtype)

    def split(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = x.masked_fill(~self.mask[..., None], 0)
        coeff = self._multiply(self.full_basis.transpose(1, 2), x)
        return self._multiply(self.low_basis, coeff), x - self._multiply(self.full_basis, coeff)

    def merge(self, low: Tensor, high: Tensor) -> Tensor:
        coeff = self._multiply(self.low_basis.transpose(1, 2), low.masked_fill(~self.low_mask[..., None], 0))
        _, high = self.split(high)
        return self._multiply(self.full_basis, coeff) + high

    def scale_detail(self, x: Tensor, gain: Tensor) -> Tensor:
        # Gains are channelwise and therefore commute with the temporal projector.
        _, high = self.split(x)
        return x.masked_fill(~self.mask[..., None], 0) + (gain - 1) * high

    @staticmethod
    def interpolate(x: Tensor, src: Tensor, dst: Tensor, extent: int) -> Tensor:
        """Resample hidden states only, on cell-centred masked grids."""
        bin_index = torch.arange(extent, device=x.device)
        loc = ((bin_index + .5) * src[:, None] / dst[:, None] - .5).clamp(min=0)
        loc = loc.minimum(src[:, None] - 1)
        left = loc.long()
        right = (left + 1).minimum(src[:, None] - 1)
        batch = torch.arange(len(src), device=x.device)[:, None]
        weight = (loc - left).to(x.dtype)
        weight = weight.reshape(*weight.shape, *([1] * (x.ndim - 2)))
        return x[batch, left].lerp(x[batch, right], weight)


class TemporalGrid(SpectralGrid):
    """Orthogonal box pooling on the same low grid size as the DCT control."""

    def __init__(self, lengths: Tensor, frames: int, fps: Tensor, cutoff: float):
        self.lengths = lengths
        self.mask = valid_mask(lengths, frames)
        self.low_lengths = (2 * cutoff * lengths / fps).floor().long().add(1).minimum(lengths)
        width = int(self.low_lengths.max())
        self.low_mask = valid_mask(self.low_lengths, width)
        i = torch.arange(frames, device=lengths.device)[None, :]
        # Every bin receives at least one valid frame because K <= T.
        bins = (i * self.low_lengths[:, None]) // lengths[:, None]
        k = torch.arange(width, device=lengths.device)
        membership = (bins[..., None] == k) & self.mask[..., None]
        self.pool = membership.float() / membership.sum(1, keepdim=True).clamp_min(1).sqrt()

    def split(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = x.masked_fill(~self.mask[..., None], 0)
        low = self._multiply(self.pool.transpose(1, 2), x)
        return low, x - self._multiply(self.pool, low)

    def merge(self, low: Tensor, high: Tensor) -> Tensor:
        _, high = self.split(high)
        return self._multiply(self.pool, low.masked_fill(~self.low_mask[..., None], 0)) + high
