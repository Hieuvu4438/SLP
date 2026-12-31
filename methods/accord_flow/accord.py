"""What several readings of one sentence agree on, and only as far as a sentence decides it.

Two people who sign the same sentence share the slow path of the hands (where, which sign) and hardly anything faster than about 1 Hz (CSL-Daily,
docs/slp_research/REVIEW_29.md, section 4). So readings are averaged below a border and each keeps its own movement above it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

RATE = 6.25  # tokens per second: 25 frames per second, 4 frames per token


def slower(x: Tensor, tok: Tensor, hz: float) -> Tensor:
    """the part of x [B,M,D] slower than hz: a Gaussian over the tokens [B,M] of each clip that halves the power at hz. At the ends only the
    tokens there are count, so a constant stays the same"""
    sigma = math.sqrt(math.log(2)) / (2 * math.pi * hz) * RATE
    r = max(1, math.ceil(4 * sigma))
    k = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (k / sigma) ** 2)[None, None]
    m = tok.float()[:, None]
    b, n, d = x.shape
    y = F.conv1d((x.float() * tok[..., None]).transpose(1, 2).reshape(b * d, 1, n), g, padding=r).view(b, d, n)
    return (y / F.conv1d(m, g, padding=r).clamp_min(1e-6) * m).transpose(1, 2)


def accord(x: list[Tensor], tok: Tensor, hz: float | None) -> list[Tensor]:
    """readings [B,M,D] -> each with the slow part of their mean and its own fast part; hz None = the mean itself, at every speed"""
    if len(x) == 1:
        return x
    mean = torch.stack([q.float() for q in x]).mean(0)
    return [mean * tok[..., None] if hz is None else q + slower(mean - q, tok, hz) for q in x]
