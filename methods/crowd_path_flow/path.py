"""The path of a motion: what changes slower than `hz`. A sentence decides the path; the faster part is the signer's own."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

RATE = 25 / 4  # tokens per second


def path(x: Tensor, tok: Tensor, hz: float = 1.0) -> Tensor:
    """Gaussian low-pass of x [B,M,D] over the valid tokens [B,M], half power at hz; the ends are normalised, so a constant stays a constant"""
    s = 0.8326 / (2 * math.pi * hz) * RATE
    r = max(1, math.ceil(4 * s))
    w = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device).float() / s) ** 2)
    m = tok.float()[..., None]

    def f(z: Tensor) -> Tensor:
        b, n, d = z.shape
        return F.conv1d(z.transpose(1, 2).reshape(-1, 1, n), w[None, None], padding=r).view(b, d, n).transpose(1, 2)

    with torch.autocast(x.device.type, enabled=False):
        return f(x.float() * m) / f(m).clamp_min(1e-6) * m
