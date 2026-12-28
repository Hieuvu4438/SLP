"""Confidence-calibrated optimal-transport handshape decisions.

Frequency-balanced dual prices (`prices`) maximize expected accuracy under the real marginal
handshape distribution. When a frame's shape posterior has high entropy (low certainty), a fixed
hard blend snaps to a wrong prototype ~95% of the time; `gate_weight` scales the blend smoothly
with normalized negative entropy 1 - H(p)/log(K), passing crisp lexical shapes where the renderer
is confident while letting the coupled transport handle ambiguous frames smoothly.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .layers import smooth

LEFT, RIGHT = slice(30, 75), slice(75, 120)


def prices(gain: Tensor, share: Tensor, rounds: int = 600) -> Tensor:
    """Dual prices [K] such that argmax(gain - price) matches real marginal frequencies `share`."""
    top = gain.topk(2).values
    rate, price, best, off = (top[:, 0] - top[:, 1]).mean(), torch.zeros_like(share), None, 9.0
    for it in range(rounds):
        now = torch.bincount((gain - price).argmax(-1), minlength=len(share)) / len(gain)
        if (d := float((now - share).abs().sum())) < off:
            best, off = price.clone(), d
        price += rate / (1 + it / 40) * ((now + 1e-4) / (share + 1e-4)).log()
    return best - best.mean()


def confidence(p: Tensor) -> Tensor:
    """Posterior probabilities [..., K] -> normalized certainty 1 - H(p)/log(K) in [0, 1]."""
    k = p.shape[-1]
    if k < 2:
        return torch.ones(p.shape[:-1], device=p.device, dtype=p.dtype)
    q = p.float().clamp_min(1e-9)
    ent = -(q * q.log()).sum(-1) / math.log(k)
    return (1.0 - ent).clamp(0.0, 1.0).to(p.dtype)


def gate_weight(p: Tensor | None, seen: Tensor, gate: str, shape: float, scale: float, max_w: float) -> Tensor:
    """Per-frame per-hand blend weight [B,T,2] in [0, 1], zero where hand is not seen."""
    if gate == "none":
        return torch.zeros_like(seen, dtype=torch.float32)
    if gate == "const" or p is None:
        w = torch.full(seen.shape, float(shape), device=seen.device, dtype=torch.float32)
    elif gate == "entropy":
        w = (float(scale) * confidence(p).float()).clamp(0.0, float(max_w))
    else:
        raise ValueError(f"unknown shape gate: {gate!r}")
    return w * seen.float()


class HandShapes:
    """Per-hand codebook of real palm-frame finger shapes [2,K,60] and representative poses [2,K,45]."""

    def __init__(self, joints, k: int = 0, state: dict | None = None, device: str = "cpu"):
        self.joints, self.k = joints, k
        if state:
            self.centre, self.pose, self.inside = (state[n].to(device) for n in ("centre", "pose", "inside"))
            self.k = self.centre.shape[1]

    def state(self) -> dict:
        return dict(centre=self.centre.cpu(), pose=self.pose.cpu(), inside=self.inside.cpu())

    def points(self, x: Tensor) -> Tensor:
        still = torch.zeros_like(x)
        still[..., 30:120] = x[..., 30:120]
        return self.joints(still)[1][..., 1:, :].flatten(-2)

    @torch.no_grad()
    def fit(self, x: Tensor, ok: Tensor, seed: int = 0, frames: int = 100_000, rounds: int = 25) -> HandShapes:
        gen, out = torch.Generator().manual_seed(seed), []
        for s, u in enumerate((LEFT, RIGHT)):
            ids = ok[:, s].nonzero()[:, 0]
            ids = ids[torch.randperm(len(ids), generator=gen)[:frames].to(ids.device)]
            z = torch.cat([self.points(x[q])[:, s] for q in ids.split(8192)])
            c = z[:1]
            d = (z - c).pow(2).sum(-1)
            while len(c) < min(self.k, len(z)):
                c = torch.cat((c, z[torch.multinomial(d.cpu() + 1e-9, 1, generator=gen).to(z.device)]))
                d = torch.minimum(d, (z - c[-1:]).pow(2).sum(-1))
            for _ in range(rounds):
                own = torch.cat([torch.cdist(q, c).argmin(1) for q in z.split(65536)])
                n = torch.bincount(own, minlength=len(c)).clamp_min(1)
                c = torch.where(torch.bincount(own, minlength=len(c))[:, None] > 0, torch.zeros_like(c).index_add_(0, own, z) / n[:, None], c)
            d = torch.cat([torch.cdist(q, c) for q in z.split(65536)])
            out.append((c, x[ids[d.argmin(0)]][:, u], d.min(1).values.pow(2).mean()))
        self.centre, self.pose, self.inside = (torch.stack(v) for v in zip(*out))
        return self

    @torch.no_grad()
    def fit_score(self, x: Tensor) -> Tensor:
        p = self.points(x)
        return -torch.stack([torch.cdist(p[..., s, :].flatten(0, -2), self.centre[s]).pow(2).view(*p.shape[:-2], -1) / self.inside[s] for s in (0, 1)], -2)

    def classes(self, x: Tensor) -> Tensor:
        return torch.cat([self.fit_score(q).argmax(-1) for q in x.split(8192)])

    def fingers(self, k: Tensor, seen: Tensor, width: int = 3) -> Tensor:
        """Chosen shape class [B,T,2] -> smoothed finger pose [B,T,90]."""
        return torch.cat([smooth(self.pose[s][k[..., s]], seen[..., s], width) for s in (0, 1)], -1)
