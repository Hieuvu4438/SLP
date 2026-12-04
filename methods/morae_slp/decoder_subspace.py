"""Decoder readout directions with an explicit cost for off-target change."""

from __future__ import annotations

import torch


def readout_basis(edited, preserved, rank, *, ridge=.10):
    """Top generalized eigenspace H v = lambda (B + ridge * I) v.

    Return a Euclidean-orthonormal basis of the selected subspace so that all
    rank-matched edits can use the same norm and optimizer.
    """
    b = preserved.double()
    h = edited.double()
    identity = torch.eye(len(b), dtype=b.dtype, device=b.device)
    regularized = b + ridge * b.diag().mean().clamp_min(1e-12) * identity
    lower = torch.linalg.cholesky(regularized)
    left = torch.linalg.solve_triangular(lower, h, upper=False)
    z = torch.linalg.solve_triangular(lower, left.T, upper=False).T
    _, eigenvectors = torch.linalg.eigh(.5 * (z + z.T))
    axes = torch.linalg.solve_triangular(lower.T, eigenvectors[:, -rank:], upper=True)
    return torch.linalg.qr(axes).Q.to(edited.dtype)


def limit_rms(values, valid, cap):
    rms = ((values.square().mean(-1) * valid).sum(-1)
           / valid.sum(-1).clamp_min(1)).clamp_min(1e-12).sqrt()
    return values * (cap / rms).clamp_max(1.)[:, None, None] * valid[..., None]


def distance_signature(points):
    """Distances normalized by their within-point-set RMS."""
    offsets = points[..., :, None, :] - points[..., None, :, :]
    distance = torch.linalg.vector_norm(offsets, dim=-1)
    scale = distance.square().mean((-1, -2), keepdim=True).clamp_min(1e-8).sqrt()
    return distance / scale
