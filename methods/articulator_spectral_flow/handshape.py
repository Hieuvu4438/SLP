"""Similarity-invariant shape loss on the SOKE 21-joint hand regressor."""

import torch
from torch import Tensor


def normalized_distances(points: Tensor) -> Tensor:
    """Unit-RMS edge lengths for every unordered pair of hand landmarks."""
    i, j = torch.triu_indices(points.shape[-2], points.shape[-2], offset=1, device=points.device)
    edges = torch.linalg.vector_norm(points[..., i, :] - points[..., j, :], dim=-1)
    scale = edges.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return edges / scale


def handshape_loss(predicted: Tensor, reference: Tensor, flow_time: Tensor) -> Tensor:
    """Penalize local articulation more where the flow endpoint is well constrained."""
    err = (normalized_distances(predicted) - normalized_distances(reference)).square()
    return (err.mean(dim=(1, 2, 3)) * flow_time).mean()
