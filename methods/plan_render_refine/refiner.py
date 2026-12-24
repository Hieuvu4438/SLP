"""Residual flow on top of the renderer: gives back the variety and sharpness that a regression averages away.

The flow starts from  render + sigma * noise  and predicts the clean motion, so content and posture, which the renderer
already explains, stay outside. sigma is the spread of the residual per channel. The flow learns on the renderer's own
training clips. There the rendering shows the right signs, and what is missing is detail. On sentences that are new to the
renderer the residual also holds other signs, and a flow that learns there exchanges what the plan has decided.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .layers import smooth
from .losses import JOINT, distances
from .renderer import ARM, LEFT, POSE, RIGHT, Renderer, lowered, slower
from .warping import monotone_map, paths, sample_at


class Refiner(Renderer):
    def __init__(self, *args, **kw):
        super().__init__(*args, arms=False, source=2 * POSE + 2, **kw)

    def forward(self, h, layout, signer, x: Tensor, base: Tensor, p: Tensor, t: Tensor, text=None) -> Tensor:
        """x noisy motion, base rendered motion, p probability that a hand is out of sight -> clean motion"""
        return base + super().forward(h, *layout, signer, text, torch.cat((x, base, p), -1), t)


def to_time_line(joints, base: Tensor, batch: dict) -> dict[str, Tensor]:
    """reference motion warped smoothly onto the time line of the rendered motion"""
    with torch.no_grad():
        body, hands = joints(base)
        c = distances(body, batch["body"]).mean(0)
        for s in (0, 1):
            c = c + 0.5 * distances(hands[:, :, s], batch["hands"][:, :, s]).mean(0) * batch["ok"][:, None, :, s]
        n = batch["mask"].sum(1).tolist()
        f = monotone_map(*paths(c, n, n), batch["mask"])
        y = {k: sample_at(batch[k], f) for k in ("x", "body", "hands")}
        return y | dict(ok=sample_at(batch["ok"].float(), f) > 0.99)


def spread(base: Tensor, x: Tensor, ok: Tensor, size: int = 65536) -> Tensor:
    """root mean square of reference x - rendering base per channel over all frames [N,133], seen hands [N,2] only"""
    v = k = 0.0
    for a, b, o in zip(base.split(size), x.split(size), ok.split(size)):
        m = F.pad(o.float().repeat_interleave(45, 1), (30, 13), value=1.0)
        v, k = v + ((b - a) ** 2 * m).sum(0), k + m.sum(0)
    return (v / k.clamp_min(1)).sqrt().clamp(0.05, 1.5)


def refine_losses(joints, x1: Tensor, y: dict, mask: Tensor, sigma: Tensor) -> dict[str, Tensor]:
    x1, m, ok = x1.float(), mask.float(), y["ok"].float()
    w = m / m.sum()
    e = F.smooth_l1_loss(x1 / sigma, y["x"] / sigma, beta=0.5, reduction="none")
    hand = torch.stack([e[..., u].mean(-1) for u in (LEFT, RIGHT)], -1)
    pose = ((e[..., :30].mean(-1) + 0.3 * e[..., 120:].mean(-1) + (hand * ok).mean(-1)) * w).sum()
    body, hands = joints(x1)
    joint = 10 * (((body - y["body"]).norm(dim=-1).mean(-1) + ((hands - y["hands"]).norm(dim=-1).mean(-1) * ok).mean(-1)) * w).sum()
    db, dh = ((a[:, 1:] - a[:, :-1] - b[:, 1:] + b[:, :-1]).norm(dim=-1).mean(-1) for a, b in ((body, y["body"]), (hands, y["hands"])))
    speed = 10 * ((db + (dh * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w[:, 1:] * m[:, :-1]).sum()
    return dict(pose=pose, joint=joint, speed=speed)


def integrate(clean, x: Tensor, steps: int) -> Tensor:
    """from noise x at t = 0 to motion at t = 1 along x_t = (1 - t) noise + t motion; clean(x, t) predicts the motion

    Second order from the previous prediction (DPM-Solver++ 2M), short steps at both ends. Even first-order steps end with
    too little movement: on PHOENIX, 25 of them gave a fifth less of the slow part.
    """
    ts = [(1 - math.cos(math.pi * i / steps)) / 2 for i in range(steps + 1)]
    lam = [math.log(t / (1 - t)) if 0 < t < 1 else math.inf for t in ts]
    old = None
    for i in range(steps - 1):
        a, b = ts[i], ts[i + 1]
        now = clean(x, a)
        d = now + (now - old) * (lam[i + 1] - lam[i]) / (2 * (lam[i] - lam[i - 1])) if i > 1 else now
        x, old = (1 - b) / (1 - a) * x + (b - a * (1 - b) / (1 - a)) * d, now
    return clean(x, ts[-2])


def meeting(joints, x: Tensor, mask: Tensor, near: float, far: float, width: int = 9) -> Tensor:
    """[B,T,1] 1 where the wrists are closer than `near` metres, 0 where they are farther apart than `far`; smooth in time"""
    body, _ = joints(x)
    d = (body[..., JOINT[0][2], :] - body[..., JOINT[1][2], :]).norm(dim=-1, keepdim=True)
    return smooth(((far - d) / (far - near)).clamp(0, 1), mask, width)


def ends(mask: Tensor, frames: int) -> Tensor:
    """[B,T,1] 0 at the first and at the last frame of a clip, 1 from `frames` frames on"""
    t = torch.arange(mask.shape[1], device=mask.device)[None]
    d = torch.minimum(t, mask.sum(1, keepdim=True) - 1 - t).clamp_min(0)
    return (0.5 * math.pi * (d / frames).clamp(max=1)).sin().square()[..., None]


def rejoin(x: Tensor, base: Tensor, gone: Tensor, mask: Tensor, slow, joints=None, meet=None, fade: int = 0) -> Tensor:
    """the fast movement of the refined motion x on the slow movement of the rendering `base`

    What is slower than one or two signs is where and in which posture somebody signs. The sentence does not tell it, the
    rendering is its best guess, and any other choice is far from the reference; what is faster is how a real hand moves.
    slow = border in Hz for trunk + arms, fingers, face; 0 = only the mean posture of the clip stays the rendered one. An
    arm at rest keeps its rendered pose.

    Whether two hands meet is not a matter of degree either, and in the mean of several places they do not. meet = (near, far)
    in metres: where the wrists of the refined motion come this close, its arms are taken with their slow movement.

    At its first and last frame a clip has neighbours on one side only, so slow and fast cannot be told apart, and an arm that
    is being lowered would fall. There the motion returns to the rendering, over `fade` frames.
    """
    down = lowered(gone, mask)

    def on(border):
        y = torch.cat([x[..., u] - slower(x[..., u] - base[..., u], mask, hz) for u, hz in zip((slice(0, 30), slice(30, 120), slice(120, POSE)), border)], -1)
        for a, d in zip(ARM, down.unbind(-1)):
            y[..., a] = torch.lerp(y[..., a], base[..., a], d[..., None])
        return y

    y = on(slow)
    if meet:
        z = on((0, 0, 0))
        w = meeting(joints, z, mask, *meet).to(z)
        for a in ARM:
            y[..., a] = torch.lerp(y[..., a], z[..., a], w)
    return base + ends(mask, fade).to(y) * (y - base) if fade else y


@torch.no_grad()
def sample(net: Refiner, h, layout, signer, base: Tensor, p: Tensor, sigma: Tensor, tau: float = 1.0, steps: int = 6,
           generator: torch.Generator | None = None, text=None, slow=(0, 0, 0), fade: int = 0, randn=torch.randn) -> Tensor:
    """integrates the flow; tau scales the starting noise (0 = no variation)"""
    x = base + tau * sigma * randn(base.shape, device=base.device, generator=generator)
    x = integrate(lambda x, t: net(h, layout, signer, x, base, p, torch.full((len(x),), t, device=x.device), text).float(), x, steps)
    return rejoin(x, base, p, layout[3], slow, fade=fade)
