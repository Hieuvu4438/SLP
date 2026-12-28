"""Coupled 4-part blind posterior-mean transport with temporally smooth perturbations.

Because training pairs use out-of-fold renderer predictions (never oracle GT handshapes), there is
zero GT leakage between hands and arms. All four articulators (trunk+arms, left hand, right hand,
face) therefore exchange features via cross-part attention at every layer while remaining 100%
blind to the sentence and to the initial rendering (holding slow trunk+arm frequencies below `hold` Hz).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import rope, slower, smooth, time_features
from .renderer import ARM, POSE, lowered
from .warping import distances, monotone_map, paths, sample_at

PARTS = (
    [*range(0, 30)],      # trunk + arms (collar, shoulder, elbow, wrist)
    [*range(30, 75)],     # left fingers
    [*range(75, 120)],    # right fingers
    [*range(120, POSE)],  # jaw + face expression
)
N_PARTS = len(PARTS)


class CoupledBlock(nn.Module):
    """Per-part windowed temporal self-attention + cross-part articulator attention + AdaLN FFN."""

    def __init__(self, d: int, heads: int = 6, drop: float = 0.1, coupled: bool = True):
        super().__init__()
        self.h, self.drop, self.coupled = heads, drop, coupled
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ad = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ad.weight)
        nn.init.zeros_(self.ad.bias)
        if coupled:
            self.np = nn.LayerNorm(d)
            self.pqkv, self.po = nn.Linear(d, 3 * d), nn.Linear(d, d)
            nn.init.zeros_(self.po.weight)
            nn.init.zeros_(self.po.bias)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))

    def forward(self, x: Tensor, see: Tensor, pos: Tensor, c: Tensor) -> Tensor:
        """x [B, P, N, D], see [B, N, N], pos [B, N], c [B, P, N, D]."""
        b, p, n, d = x.shape
        dp = self.drop if self.training else 0.0
        s1, r1, g1, s2, r2, g2 = self.ad(c).chunk(6, -1)
        # 1. Windowed temporal self-attention per articulator
        y = (self.n1(x) * (1 + r1) + s1).reshape(b * p, n, d)
        q, k, v = self.qkv(y).view(b * p, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        pos_p = pos[:, None].expand(b, p, n).reshape(b * p, n)
        see_p = see[:, None].expand(b, p, n, n).reshape(b * p, 1, n, n)
        att = F.scaled_dot_product_attention(rope(q, pos_p), rope(k, pos_p), v, attn_mask=see_p, dropout_p=dp)
        att = self.o(att.transpose(1, 2).reshape(b * p, n, d)).view(b, p, n, d)
        x = x + (1 + g1) * F.dropout(att, self.drop, self.training)
        # 2. Cross-part attention across the 4 articulators at every step
        if self.coupled:
            xp = self.np(x).transpose(1, 2).reshape(b * n, p, d)
            pq, pk, pv = self.pqkv(xp).view(b * n, p, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            pa = F.scaled_dot_product_attention(pq, pk, pv, dropout_p=dp)
            pa = self.po(pa.transpose(1, 2).reshape(b * n, p, d)).view(b, n, p, d).transpose(1, 2)
            x = x + F.dropout(pa, self.drop, self.training)
        # 3. Feed-forward with AdaLN
        return x + (1 + g2) * F.dropout(self.ff(self.n2(x) * (1 + r2) + s2), self.drop, self.training)


class CoupledTransport(nn.Module):
    """4-part blind transport network: x [B,T,133] at flow time t -> clean real motion x1 [B,T,133]."""

    def __init__(self, width: int = 384, layers: int = 6, heads: int = 6, window: int = 16, drop: float = 0.1,
                 told: bool = False, coupled: bool = True):
        super().__init__()
        self.told, self.coupled, self.window = told, coupled, window
        self.inp = nn.ModuleList(nn.Conv1d(len(u) * (1 + told) + 3, width, 5, padding=2) for u in PARTS)
        self.down = nn.ModuleList(nn.Conv1d(width, width, 4, 2, 1) for _ in PARTS)
        self.part_emb = nn.Parameter(torch.randn(1, N_PARTS, 1, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(CoupledBlock(width, heads, drop, coupled=coupled) for _ in range(layers))
        self.up = nn.ModuleList(nn.ConvTranspose1d(width, width, 4, 2, 1) for _ in PARTS)
        self.out = nn.ModuleList(
            nn.Sequential(nn.GELU(), nn.Conv1d(width, width, 5, padding=2), nn.GELU(), nn.Conv1d(width, len(u), 5, padding=2))
            for u in PARTS
        )
        for head in self.out:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, x: Tensor, gone: Tensor, mask: Tensor, t: Tensor, base: Tensor | None = None) -> Tensor:
        b, n, _ = x.shape
        m = mask[:, None].float()
        gone = gone.round()  # seen or not, in training and in use: a probability only mixes poses, it must not shrink the fingers told here
        seen = F.pad((1 - gone).repeat_interleave(45, -1), (30, 13), value=1.0)
        t_step = t if t.dim() == 2 else t[:, None].expand(-1, n // 2)
        t_full = t_step.repeat_interleave(2, 1)[..., None]
        xs, bs = x * seen, (None if (base is None or not self.told) else base * seen)
        skips, downs = [], []
        for k, u in enumerate(PARTS):
            z = torch.cat((xs[..., u], gone, t_full, *([] if bs is None else [bs[..., u]])), -1)
            sk = F.gelu(self.inp[k](z.transpose(1, 2) * m)) * m
            skips.append(sk)
            downs.append(self.down[k](sk).transpose(1, 2))
        y = torch.stack(downs, 1) + self.part_emb  # [B, 4, N, D]
        half = (F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0)[:, : y.shape[2]]
        pos = torch.arange(y.shape[2], device=x.device)[None].expand(b, -1)
        near = (pos[:, :, None] - pos[:, None]).abs()
        see = half[:, None] & (near <= self.window) | (near == 0)
        ct = self.time(time_features(t_step.flatten())).view(b, 1, y.shape[2], -1) + self.part_emb
        for blk in self.blocks:
            y = blk(y, see, pos, ct)
        delta = torch.zeros(b, n, POSE, device=x.device, dtype=torch.float32)
        for k, u in enumerate(PARTS):
            h = self.up[k](y[:, k].transpose(1, 2))[..., :n] + skips[k]
            delta[..., u] = self.out[k](h).transpose(1, 2).float()
        return x.float() + delta


def smooth_noise(shape, ell: float, device, gen=None) -> Tensor:
    """Temporally correlated unit-variance Gaussian noise along axis 1 (time); ell <= 0 -> IID white noise."""
    z = torch.randn(shape, device=device, generator=gen)
    if not ell or ell <= 0 or shape[1] < 3:
        return z
    r = max(1, min(shape[1] - 1, math.ceil(3 * ell)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=device, dtype=torch.float32) / ell) ** 2)
    k = k / k.pow(2).sum().sqrt()
    zp = F.pad(z.transpose(1, 2), (r, r), mode="reflect")
    return F.conv1d(zp.flatten(0, 1)[:, None], k[None, None]).view(shape[0], shape[2], shape[1]).transpose(1, 2)


def levels(clips: int, steps: int, share: float, device=None) -> Tensor:
    u, v = torch.rand(2, clips, 1, device=device)
    return torch.where(torch.rand(clips, steps, device=device) < share, v, u)


def spread(base: Tensor, x: Tensor, ok: Tensor, size: int = 65536) -> Tensor:
    v = k = 0.0
    for a, b, o in zip(base.split(size), x.split(size), ok.split(size)):
        m = F.pad(o.float().repeat_interleave(45, 1), (30, 13), value=1.0)
        v, k = v + ((b - a) ** 2 * m).sum(0), k + m.sum(0)
    return (v / k.clamp_min(1)).sqrt().clamp(0.05, 1.5)


@torch.no_grad()
def to_time_line(kinematics, base: Tensor, batch: dict) -> dict[str, Tensor]:
    body, hands, _ = kinematics(base)
    c = distances(body, batch["body"]).mean(0)
    for s in (0, 1):
        c = c + 0.5 * distances(hands[:, :, s], batch["hands"][:, :, s]).mean(0) * batch["ok"][:, None, :, s]
    n = batch["mask"].sum(1).tolist()
    f = monotone_map(*paths(c, n, n), batch["mask"])
    return {k: sample_at(batch[k], f) for k in ("x", "body", "hands", "wrist_r")} | dict(ok=sample_at(batch["ok"].float(), f) > 0.99)


@torch.no_grad()
def carry(net: CoupledTransport, base: Tensor, gone: Tensor, mask: Tensor, noise: Tensor, steps: int,
          hold: float | None = None, free: Tensor | None = None) -> Tensor:
    """DPM-Solver++ 2M transport along x_t = (1-t)(base + noise) + t*x1, holding trunk+arms below `hold` Hz."""
    told = getattr(net, "told", False)
    x, old, rest = noise + (0 if told else base), None, 1.0 if free is None else 1 - free
    ts = [(1 - math.cos(math.pi * i / steps)) / 2 for i in range(steps + 1)]
    lam = [math.log(t / (1 - t)) if 0 < t < 1 else math.inf for t in ts]

    def back(z: Tensor, t: float) -> Tensor:
        if hold is None:
            return z
        off = z[..., :30] - (t if told else 1) * base[..., :30] - (1 - t) * noise[..., :30]
        return torch.cat((z[..., :30] - rest * slower(off, mask, hold), z[..., 30:]), -1)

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


def meeting(kinematics, x: Tensor, mask: Tensor, near: float, far: float, width: int = 9) -> Tensor:
    body, _, _ = kinematics(x)
    d = (body[..., 5, :] - body[..., 6, :]).norm(dim=-1, keepdim=True)
    return smooth(((far - d) / (far - near)).clamp(0, 1), mask, width)
