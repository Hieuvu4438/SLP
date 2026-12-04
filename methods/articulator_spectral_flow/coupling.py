"""Minibatch assignment controls for the linear conditional path."""

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from .spectral import SpectralGrid


@torch.no_grad()
def match_noise(noise: Tensor, target: Tensor, lengths: Tensor, fps: Tensor,
                mode: str, cutoff: float, strength: float) -> Tensor:
    """Assign candidate Gaussian draws to target clips before masking.

    The mask and text travel with the target. Each target compares all noise
    candidates over its own valid prefix. A donor's padded extent never sets
    the support of its recipient.
    """
    if mode == "independent":
        return noise
    with torch.autocast(device_type=noise.device.type, enabled=False):
        frames = noise.shape[1]
        prefix_energy = noise.square().sum(-1).cumsum(1)
        noise_energy = prefix_energy[:, lengths - 1]
        dot = noise.flatten(1) @ target.flatten(1).T
        cost = (noise_energy - 2 * dot + target.square().sum((1, 2))).clamp_min(0)
        cost = cost / lengths
        if mode == "spectral_ot":
            grid = SpectralGrid(lengths, frames, fps, cutoff)
            _, high = grid.split(target)
            # Compute each target's donor low energies on its own DCT grid.
            spectral = torch.empty_like(cost)
            grouped = torch.stack((lengths, grid.low_lengths), dim=1)
            for pair in grouped.unique(dim=0):
                cols = (grouped == pair).all(dim=1).nonzero().flatten()
                low_basis = grid.full_basis[cols[0]]
                low_energy = (low_basis.T @ noise).square().sum((1, 2))
                high_dot = noise.flatten(1) @ high[cols].flatten(1).T
                high_energy = high[cols].square().sum((1, 2))
                residual = noise_energy[:, cols] - low_energy[:, None] - 2 * high_dot + high_energy
                spectral[:, cols] = residual.clamp_min(0) / lengths[cols]
            cost = cost + strength * cost.mean() * spectral / spectral.mean().clamp_min(1e-8)
        elif mode != "pose_ot":
            raise ValueError("coupling must be independent, pose_ot, or spectral_ot")
    rows, cols = linear_sum_assignment(cost.cpu().numpy())
    donors = torch.empty(len(noise), dtype=torch.long)
    donors[cols] = torch.from_numpy(rows)
    return noise.index_select(0, donors.to(noise.device))
