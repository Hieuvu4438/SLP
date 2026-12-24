"""Transport: the rendering is carried to real motion; no motion is sampled for the sentence.

A flow that is told the sentence draws one of its possible motions, and the squared distance of a draw to the reference is
twice that of the mean. What the renderer lacks, however, is not another content but the way in which real motion moves: it
is the mean of all that could have been signed, so it is too small and too smooth. The flow here starts at the rendering
plus a little noise, ends at the reference on the time line of the rendering, and sees nothing but its own state. So it can
only learn the shortest way from the distribution of renderings to that of real motion (posterior-mean rectified flow,
Ohayon et al. 2025), and every point on that way is the best motion of its realism (Freirich et al. 2021).

Distance is lost almost only by the slow part of that way, below 1 Hz: where somebody holds the hands and in which posture,
which the sentence does not tell. So this part stays as rendered and the fast part is used (`rejoin` in refiner.py).

It learns with two noise levels in one clip (Self-Flow, Chefer et al. 2026): a random part of the steps stands at a second
time of the flow. Of that method only this part is used; its feature loss changed nothing here.

Trunk, arms and face have one network and the fingers another. The fingers of the training pairs already show the hand shapes
of the reference, as the shapes are decided before; a network for the arms could read the right movement off them.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Block, time_features
from .refiner import integrate, rejoin
from .renderer import POSE

PARTS = ([*range(30), *range(120, POSE)], [*range(30, 120)])


class Stream(nn.Module):
    """the channels `keep` of a motion [B,T,133] -> the same channels of the real motion. t = time of the flow (0 rendering,
    1 real) of every clip [B] or of every step of 2 frames [B,T/2]. The network sees its channels, the times and where the
    hands are out of sight; every step sees `window` steps on both sides"""

    def __init__(self, keep: list[int], d: int = 384, layers: int = 6, heads: int = 6, window: int = 16, drop: float = 0.1):
        super().__init__()
        self.keep, self.window = keep, window
        self.inp, self.down = nn.Conv1d(len(keep) + 3, d, 5, padding=2), nn.Conv1d(d, d, 4, 2, 1)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, cond=d, drop=drop) for _ in range(layers)])
        self.up = nn.ConvTranspose1d(d, d, 4, 2, 1)
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, len(keep), 5, padding=2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: Tensor, gone: Tensor, mask: Tensor, t: Tensor) -> Tensor:
        n, m, seen = x.shape[1], mask[:, None].float(), F.pad((1 - gone).repeat_interleave(45, -1), (30, 13), value=1.0)
        t = t if t.dim() == 2 else t[:, None].expand(-1, n // 2)
        z = torch.cat(((x * seen)[..., self.keep], gone, t.repeat_interleave(2, 1)[..., None]), -1)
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
    def __init__(self, width: int = 384, layers: int = 6, heads: int = 6, window: int = 16, drop: float = 0.1):
        super().__init__()
        self.streams = nn.ModuleList([Stream(u, width, layers, heads, window, drop) for u in PARTS])

    def forward(self, x: Tensor, gone: Tensor, mask: Tensor, t: Tensor) -> Tensor:
        """x [B,T,133] at time t [B], gone [B,T,2] 1 where a hand is out of sight -> real motion"""
        y = x.clone()
        for s in self.streams:
            y[..., s.keep] = s(x, gone, mask, t).to(y.dtype)
        return y


def levels(clips: int, steps: int, share: float, device=None) -> Tensor:
    """time of the flow for every step [B,N]: one for the clip, and a second one for a random `share` of its steps"""
    u, v = torch.rand(2, clips, 1, device=device)
    return torch.where(torch.rand(clips, steps, device=device) < share, v, u)


def transport_losses(joints, x1: Tensor, y: dict, mask: Tensor, sigma: Tensor) -> dict[str, Tensor]:
    """squared errors of pose, joints and joint velocities: their minimum is the mean, which a flow needs to end in the right
    distribution"""
    w, ok, m = mask.float() / mask.sum(), y["ok"].float(), mask.float()
    e = ((x1 - y["x"]) / sigma) ** 2
    hand = e[..., 30:120].unflatten(-1, (2, 45)).mean(-1)
    pose = ((e[..., :30].mean(-1) + 0.3 * e[..., 120:].mean(-1) + (hand * ok).mean(-1)) * w).sum()
    db, dh = (a - b for a, b in zip(joints(x1), (y["body"], y["hands"])))
    joint = 100 * ((db.pow(2).sum(-1).mean(-1) + (dh.pow(2).sum(-1).mean(-1) * ok).mean(-1)) * w).sum()
    vb, vh = db[:, 1:] - db[:, :-1], dh[:, 1:] - dh[:, :-1]
    speed = 2500 * ((vb.pow(2).sum(-1).mean(-1) + (vh.pow(2).sum(-1).mean(-1) * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w[:, 1:] * m[:, :-1]).sum()
    return dict(pose=pose, joint=joint, speed=speed)


@torch.no_grad()
def carry(net: Transport, base: Tensor, gone: Tensor, mask: Tensor, sigma: Tensor, start: float, steps: int,
          generator: torch.Generator | None = None, slow=(0, 0, 0), joints=None, meet=None, fade: int = 0) -> Tensor:
    """the rendering `base` carried to real motion, of which only what is faster than `slow` Hz is taken (see `rejoin`)"""
    x = base + start * sigma * torch.randn(base.shape, device=base.device, generator=generator)
    x = integrate(lambda x, t: net(x, gone, mask, torch.full((len(x),), t, device=x.device)), x, steps)
    return rejoin(x, base, gone, mask, slow, joints, meet, fade)
