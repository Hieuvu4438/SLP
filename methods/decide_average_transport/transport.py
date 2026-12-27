"""Transport: the rendering is carried to real motion; no motion is sampled for the sentence.

A flow that is told the sentence draws one of its possible motions, and the squared distance of a draw to the reference is twice
that of the mean. What the rendering lacks, however, is not another content but the way in which real motion moves: it is the mean
of all that could have been signed, so it is too small and too smooth. The flow here starts at the rendering plus a little noise,
ends at the reference on the time line of the rendering, and sees nothing but its own state. So it can only learn the shortest way
from the distribution of renderings to that of real motion (posterior-mean rectified flow, Ohayon et al. 2025), and every point on
that way is the best motion of its realism (Freirich et al. 2021).

Error is added almost only by the slow part of that way: where somebody holds the hands and in which posture, which the sentence
does not tell. So what is slower than `hold` Hz in trunk and arms is that of the rendering after every step, and the network moves
on from there: its fast movement fits the arms where they are.

It learns with two noise levels in one clip (Self-Flow, Chefer et al. 2026): a random part of the steps stands at a second time of
the flow. Trunk, arms and face have one network and the fingers another. The fingers of the training pairs already show the hand
shapes of the reference, as the shapes are decided before; a network for the arms could read the right movement off them.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Block, slower, smooth, time_features
from .renderer import ARM, POSE, lowered
from .warping import distances, monotone_map, paths, sample_at

PARTS = ([*range(30), *range(120, POSE)], [*range(30, 120)])


class Stream(nn.Module):
    """the channels `keep` of a motion [B,T,133] -> the same channels of the real motion. t = time of the flow (0 rendering,
    1 real) of every clip [B] or of every step of 2 frames [B,T/2]. The network sees its channels, the times and where the
    hands are out of sight; every step sees `window` steps on both sides. told (ablation): it also sees the rendering"""

    def __init__(self, keep: list[int], d: int = 384, layers: int = 6, heads: int = 6, window: int = 16, drop: float = 0.1, told: bool = False):
        super().__init__()
        self.keep, self.window = keep, window
        self.inp, self.down = nn.Conv1d(len(keep) * (1 + told) + 3, d, 5, padding=2), nn.Conv1d(d, d, 4, 2, 1)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, cond=d, drop=drop) for _ in range(layers)])
        self.up = nn.ConvTranspose1d(d, d, 4, 2, 1)
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, len(keep), 5, padding=2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: Tensor, gone: Tensor, mask: Tensor, t: Tensor, base: Tensor | None = None) -> Tensor:
        n, m, seen = x.shape[1], mask[:, None].float(), F.pad((1 - gone).repeat_interleave(45, -1), (30, 13), value=1.0)
        t = t if t.dim() == 2 else t[:, None].expand(-1, n // 2)
        z = torch.cat(((x * seen)[..., self.keep], gone, t.repeat_interleave(2, 1)[..., None], *([] if base is None else [(base * seen)[..., self.keep]])), -1)
        skip = F.gelu(self.inp(z.transpose(1, 2) * m)) * m
        y = self.down(skip).transpose(1, 2)
        half = (F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0)[:, : y.shape[1]]
        pos = torch.arange(y.shape[1], device=y.device)[None].expand(len(x), -1)
        near = (pos[:, :, None] - pos[:, None]).abs()
        see = half[:, None] & (near <= self.window) | (near == 0)  # steps after the end see themselves
        c = self.time(time_features(t.flatten())).view(*t.shape, -1)
        for block in self.blocks:
            y = block(y, see, pos, c)
        return x[..., self.keep] + self.out(self.up(y.transpose(1, 2))[..., :n] + skip).transpose(1, 2).float()


class Transport(nn.Module):
    def __init__(self, width: int = 384, layers: int = 6, heads: int = 6, window: int = 16, drop: float = 0.1, told: bool = False):
        super().__init__()
        self.told, self.streams = told, nn.ModuleList([Stream(u, width, layers, heads, window, drop, told) for u in PARTS])

    def forward(self, x: Tensor, gone: Tensor, mask: Tensor, t: Tensor, base: Tensor | None = None) -> Tensor:
        """x [B,T,133] at time t [B], gone [B,T,2] 1 where a hand is out of sight -> real motion"""
        y = x.clone()
        for s in self.streams:
            y[..., s.keep] = s(x, gone, mask, t, base if self.told else None).to(y.dtype)
        return y


def levels(clips: int, steps: int, share: float, device=None) -> Tensor:
    """time of the flow for every step [B,N]: one for the clip, and a second one for a random `share` of its steps"""
    u, v = torch.rand(2, clips, 1, device=device)
    return torch.where(torch.rand(clips, steps, device=device) < share, v, u)


def spread(base: Tensor, x: Tensor, ok: Tensor, size: int = 65536) -> Tensor:
    """root mean square of reference x - rendering base per channel over all frames [N,133], seen hands [N,2] only"""
    v = k = 0.0
    for a, b, o in zip(base.split(size), x.split(size), ok.split(size)):
        m = F.pad(o.float().repeat_interleave(45, 1), (30, 13), value=1.0)
        v, k = v + ((b - a) ** 2 * m).sum(0), k + m.sum(0)
    return (v / k.clamp_min(1)).sqrt().clamp(0.05, 1.5)


@torch.no_grad()
def to_time_line(joints, base: Tensor, batch: dict) -> dict[str, Tensor]:
    """reference motion warped smoothly onto the time line of the rendered motion"""
    body, hands = joints(base)
    c = distances(body, batch["body"]).mean(0)
    for s in (0, 1):
        c = c + 0.5 * distances(hands[:, :, s], batch["hands"][:, :, s]).mean(0) * batch["ok"][:, None, :, s]
    n = batch["mask"].sum(1).tolist()
    f = monotone_map(*paths(c, n, n), batch["mask"])
    return {k: sample_at(batch[k], f) for k in ("x", "body", "hands")} | dict(ok=sample_at(batch["ok"].float(), f) > 0.99)


@torch.no_grad()
def carry(net: Transport, base: Tensor, gone: Tensor, mask: Tensor, noise: Tensor, steps: int, hold: float | None = None, free: Tensor | None = None) -> Tensor:
    """the rendering `base` carried to real motion along x_t = (1 - t) (base + noise) + t motion

    hold: in trunk and arms, what is slower than so many Hz stays as rendered on the whole way; 0 = the mean posture, None = nothing. free [B,T,1]:
    1 where it may go, too. An arm at rest keeps its rendered pose.
    Second order from the previous prediction (DPM-Solver++ 2M), short steps at both ends. Even first-order steps end with too little
    movement: on PHOENIX, 25 of them gave a fifth less of the slow part.
    A network that is `told` the rendering (ablation) starts from the noise alone.
    """
    told = getattr(net, "told", False)
    x, old, rest = noise + (0 if told else base), None, 1.0 if free is None else 1 - free
    ts = [(1 - math.cos(math.pi * i / steps)) / 2 for i in range(steps + 1)]
    lam = [math.log(t / (1 - t)) if 0 < t < 1 else math.inf for t in ts]

    def back(x: Tensor, t: float) -> Tensor:
        if hold is None:
            return x
        off = x[..., :30] - (t if told else 1) * base[..., :30] - (1 - t) * noise[..., :30]
        return torch.cat((x[..., :30] - rest * slower(off, mask, hold), x[..., 30:]), -1)

    for i in range(steps):
        a, b = ts[i], ts[i + 1]
        now = net(x, gone, mask, torch.full((len(x),), a, device=x.device), base)
        if i == steps - 1:
            x = back(now, 1.0)
            break
        d = now + (now - old) * (lam[i + 1] - lam[i]) / (2 * (lam[i] - lam[i - 1])) if i > 1 else now
        x, old = back((1 - b) / (1 - a) * x + (b - a * (1 - b) / (1 - a)) * d, b), now
    for a, d in zip(ARM, lowered(gone, mask).unbind(-1)):
        x[..., a] = torch.lerp(x[..., a], base[..., a], d[..., None])
    return x


def meeting(joints, x: Tensor, mask: Tensor, near: float, far: float, width: int = 9) -> Tensor:
    """[B,T,1] 1 where the wrists are closer than `near` metres, 0 where they are farther apart than `far`; smooth in time"""
    body, _ = joints(x)
    d = (body[..., 5, :] - body[..., 6, :]).norm(dim=-1, keepdim=True)  # wrists among the 12 body joints
    return smooth(((far - d) / (far - near)).clamp(0, 1), mask, width)
