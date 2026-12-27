"""Transformer blocks and small tensor helpers shared by the renderer and the transport."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def rope(x: Tensor, pos: Tensor) -> Tensor:
    """rotary position embedding; x [B,H,N,D], pos [B,N] (may be fractional)"""
    d = x.shape[-1]
    w = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    a = pos[:, None, :, None].float() * w
    c, s, x1, x2 = a.cos(), a.sin(), x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class Block(nn.Module):
    """pre-norm self-attention + feed-forward; `cond` > 0 adds adaptive layer norm from a vector per clip [B,C] or step [B,N,C]"""

    def __init__(self, d: int, heads: int = 8, cond: int = 0, drop: float = 0.1):
        super().__init__()
        self.h, self.drop = heads, drop
        self.n1 = nn.LayerNorm(d, elementwise_affine=not cond)
        self.n2 = nn.LayerNorm(d, elementwise_affine=not cond)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.ad = nn.Linear(cond, 6 * d) if cond else None
        if cond:
            nn.init.zeros_(self.ad.weight)
            nn.init.zeros_(self.ad.bias)

    def forward(self, x: Tensor, mask: Tensor, pos: Tensor, c: Tensor | None = None) -> Tensor:
        b, n, d = x.shape
        s1, r1, g1, s2, r2, g2 = self.ad(c if c.dim() == 3 else c[:, None]).chunk(6, -1) if self.ad else (0.0,) * 6
        y = self.n1(x) * (1 + r1) + s1
        q, k, v = self.qkv(y).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        p = self.drop if self.training else 0.0
        see = mask[:, None, None] if mask.dim() == 2 else mask[:, None]  # [B,N], or [B,N,N] = what every step sees
        y = F.scaled_dot_product_attention(rope(q, pos), rope(k, pos), v, attn_mask=see, dropout_p=p)
        x = x + (1 + g1) * F.dropout(self.o(y.transpose(1, 2).reshape(b, n, d)), self.drop, self.training)
        return x + (1 + g2) * F.dropout(self.ff(self.n2(x) * (1 + r2) + s2), self.drop, self.training)


class Cross(nn.Module):
    """a Block followed by cross-attention to the sentence; text positions live on the motion time line"""

    def __init__(self, block: Block, d: int, heads: int = 8, drop: float = 0.1):
        super().__init__()
        self.b, self.h, self.drop = block, heads, drop
        self.n = nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x: Tensor, mask: Tensor, pos: Tensor, c: Tensor | None, text: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        x = self.b(x, mask, pos, c)
        t, tm, tp = text
        b, n, d = x.shape
        q = self.q(self.n(x)).view(b, n, self.h, -1).transpose(1, 2)
        k, v = self.kv(t).view(b, -1, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        p = self.drop if self.training else 0.0
        y = F.scaled_dot_product_attention(rope(q, pos), rope(k, tp), v, attn_mask=tm[:, None, None], dropout_p=p)
        return x + F.dropout(self.o(y.transpose(1, 2).reshape(b, n, d)), self.drop, self.training)


def time_features(t: Tensor, d: int = 128) -> Tensor:
    w = torch.exp(-math.log(10000) * torch.arange(d // 2, device=t.device) / (d // 2))
    a = 1000 * t[:, None].float() * w
    return torch.cat((a.cos(), a.sin()), -1)


def take(x: Tensor, i: Tensor) -> Tensor:
    """x [B,T,...] at frame indices i [B,P]"""
    return x.gather(1, i.view(*i.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))


def velocity(z: Tensor) -> Tensor:
    """frame differences with a zero last frame, same shape as z [B,T,...]"""
    return F.pad(z[:, 1:] - z[:, :-1], (0, 0) * (z.dim() - 2) + (0, 1))


def smooth(v: Tensor, mask: Tensor, width: int = 9) -> Tensor:
    """moving average over the valid frames; v [B,T,S], mask [B,T]"""
    if width < 2:
        return v * mask[..., None]
    k = mask[:, None].float()

    def pool(z):
        return F.avg_pool1d(z, width, 1, width // 2, count_include_pad=False)

    return (pool(v.transpose(1, 2) * k) / pool(k).clamp_min(1e-6)).transpose(1, 2) * mask[..., None]


def slower(y: Tensor, mask: Tensor, hz: float, fps: float = 25.0) -> Tensor:
    """what is slower than `hz` in y [B,T,D], with the mean of the clip: a Gaussian low-pass that halves the amplitude there;
    0 = the mean of the clip alone"""
    m = mask[..., None].float()
    if not hz:
        return (y.float() * m).sum(1, keepdim=True) / m.sum(1, keepdim=True) * m
    s = math.sqrt(2 * math.log(2)) / (2 * math.pi * hz) * fps
    r = math.ceil(3 * s)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=y.device) / s) ** 2)[None, None]
    up, down = (F.conv1d(z.transpose(1, 2).flatten(0, 1)[:, None], k, padding=r).view(len(z), -1, z.shape[1]) for z in (y.float() * m, m))
    return (up / down.clamp_min(1e-6)).transpose(1, 2) * m


def ema_update(ema: nn.Module, net: nn.Module, step: int, top: float = 0.999, last: int | None = None) -> None:
    """moving average of the weights over about the last ninth of the steps; `last` = plain mean of the weights since `last`
    steps, before that (last < 1) a copy of them"""
    r = min(top, (1 + step) / (10 + step)) if last is None else 1 - 1 / max(last, 1)
    with torch.no_grad():
        for a, b in zip(ema.parameters(), net.parameters()):
            a.lerp_(b, 1 - r)
