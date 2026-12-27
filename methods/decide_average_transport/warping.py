"""Compiled DTW paths for training batches (same recursion and tie breaks as slp.evaluation.metrics.dtw_path)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit
from torch import Tensor
from torch.nn import functional as F

from .layers import take

POOL = ThreadPoolExecutor(6)


@njit(nogil=True, cache=True)
def warping_path(cost):
    """cost [n,m] float64 -> frame indices (i, j) of the cheapest monotone path from the first to the last frames"""
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    step = np.zeros((n + 1, m + 1), np.uint8)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, k = acc[i - 1, j - 1], 0
            if acc[i - 1, j] < best:
                best, k = acc[i - 1, j], 1
            if acc[i, j - 1] < best:
                best, k = acc[i, j - 1], 2
            acc[i, j], step[i, j] = cost[i - 1, j - 1] + best, k
    p, q = np.empty(n + m, np.int64), np.empty(n + m, np.int64)
    i, j, size = n, m, 0
    while i > 0 and j > 0:
        p[size], q[size] = i - 1, j - 1
        size += 1
        k = step[i, j]
        i -= k != 2
        j -= k != 1
    return p[:size][::-1].copy(), q[:size][::-1].copy()


def paths(cost: Tensor, n: list[int], m: list[int]) -> tuple[Tensor, Tensor, Tensor]:
    """optimal warping paths of a batch of cost matrices [B,T,S] -> indices i, j and mask w, all [B,P]"""
    c = cost.float().cpu().numpy().astype(np.float64)
    r = list(POOL.map(lambda b: warping_path(np.ascontiguousarray(c[b, : n[b], : m[b]])), range(len(c))))
    size = max(len(p) for p, _ in r)
    i, j, w = np.zeros((len(r), size), np.int64), np.zeros((len(r), size), np.int64), np.zeros((len(r), size), np.float32)
    for b, (p, q) in enumerate(r):
        i[b, : len(p)], j[b, : len(q)], w[b, : len(p)] = p, q, 1
    return tuple(torch.from_numpy(z).to(cost.device) for z in (i, j, w))


def distances(a: Tensor, b: Tensor) -> Tensor:
    """[B,T,J,3], [B,S,J,3] -> frame-to-frame distances of every joint [J,B,T,S]"""
    a, b = (z.float().permute(2, 0, 1, 3) for z in (a, b))
    return torch.cdist(a.flatten(0, 1), b.flatten(0, 1)).unflatten(0, a.shape[:2])


def monotone_map(i: Tensor, j: Tensor, w: Tensor, mask: Tensor, width: int = 9) -> Tensor:
    """path (generated i, reference j) -> smooth monotone map from generated frames to reference frames [B,T]"""
    b, size = mask.shape
    s = torch.zeros(b, size, device=mask.device).scatter_add_(1, i, j.float() * w)
    k = torch.zeros(b, size, device=mask.device).scatter_add_(1, i, w)
    fr = torch.arange(size, device=mask.device)[None].float()
    d = (torch.where(mask, s / k.clamp_min(1), fr) - fr)[:, None]  # the shift is smoothed, so the ends stay in place
    d = F.avg_pool1d(F.pad(d, (width // 2, width // 2), mode="replicate"), width, 1)[:, 0]
    return torch.minimum(torch.cummax(fr + d, 1).values.clamp_min(0), (mask.sum(1, keepdim=True) - 1).float())


def sample_at(x: Tensor, f: Tensor) -> Tensor:
    """x [B,T,...] at fractional frame positions f [B,T]"""
    lo = f.floor().long()
    r = (f - lo).view(*f.shape, *[1] * (x.dim() - 2))
    return (1 - r) * take(x, lo) + r * take(x, (lo + 1).clamp_max(x.shape[1] - 1))
