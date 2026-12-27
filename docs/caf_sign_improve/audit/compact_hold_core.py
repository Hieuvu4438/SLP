"""The transport of the compact renderer with the slow part of trunk and arms held; shared by compact_hold.py and shape_law.py."""

import math

import torch

from methods.plan_render_refine.renderer import ARM, lowered, slower


def held(net, base, gone, mask, sigma, start, steps, gen, hz, free=None):
    """as transport.carry, but after every step what is slower than `hz` in trunk and arms is that of the start again; free [B,T,1] = 1
    where it may go"""
    noise = start * sigma * torch.randn(base.shape, device=base.device, generator=gen)
    x, old, u = base + noise, None, slice(0, 30)
    ts = [(1 - math.cos(math.pi * i / steps)) / 2 for i in range(steps + 1)]
    lam = [math.log(t / (1 - t)) if 0 < t < 1 else math.inf for t in ts]
    rest = 1 if free is None else 1 - free

    def back(x, t):
        off = x[..., u] - base[..., u] - (1 - t) * noise[..., u]
        return torch.cat((x[..., u] - rest * slower(off, mask, hz), x[..., 30:]), -1)

    for i in range(steps):
        a, b = ts[i], ts[i + 1]
        now = net(x, gone, mask, torch.full((len(x),), a, device=x.device))
        if i == steps - 1:
            x = back(now, 1.0)
            break
        d = now + (now - old) * (lam[i + 1] - lam[i]) / (2 * (lam[i] - lam[i - 1])) if i > 1 else now
        x, old = back((1 - b) / (1 - a) * x + (b - a * (1 - b) / (1 - a)) * d, b), now
    for a, d in zip(ARM, lowered(gone, mask).unbind(-1)):
        x[..., a] = torch.lerp(x[..., a], base[..., a], d[..., None])
    return x
