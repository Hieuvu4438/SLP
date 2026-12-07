"""Text-conditional rectified flow and a separately trained duration predictor."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import Attention, mlp, sinusoidal
from .pose import PARTS, part_mean


class FlowBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.self_attn = Attention(width, heads, dropout)
        self.text_attn = Attention(width, heads, dropout)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(width)
        self.ffn = mlp(width, dropout)

    def forward(self, x, valid, text, text_valid, cond, positions=None):
        a, b, gate, c, d, gate_ffn = self.modulation(cond[:, None]).chunk(6, -1)
        h = self.norm(x) * (1 + a) + b
        x = x + gate * self.self_attn(h, h, valid, queries=valid, rotary_positions=positions)
        x = x + self.text_attn(self.cross_norm(x), text, text_valid, queries=valid)
        x = x + gate_ffn * self.ffn(self.norm(x) * (1 + c) + d)
        return x.masked_fill(~valid[..., None], 0)


class LatentFlow(nn.Module):
    def __init__(self, latent_dim, text_dim, width, depth, heads, dropout, rotary_time=False):
        super().__init__()
        self.width = width
        self.rotary_time = rotary_time
        if rotary_time and (width // heads) % 2:
            raise ValueError('Rotary attention requires even head dimensions')
        self.lift = nn.ModuleList(nn.Linear(latent_dim, width) for _ in PARTS)
        self.down = nn.ModuleList(nn.Linear(width, latent_dim) for _ in PARTS)
        self.part = nn.Embedding(3, width)
        self.lang = nn.Embedding(3, width)
        self.clock = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.text = nn.Linear(text_dim, width)
        self.null = nn.Parameter(torch.zeros(width))
        self.blocks = nn.ModuleList(FlowBlock(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, y, tau, text, text_valid, language, valid, drop=None):
        b, k, _, _ = y.shape
        x = torch.stack([layer(y[:, :, i]) for i, layer in enumerate(self.lift)], 2)
        positions = torch.arange(k, device=y.device)
        if not self.rotary_time:
            x = x + sinusoidal(positions, self.width)[:, None].to(x.dtype)
        x = (x + self.part.weight.to(x.dtype)).flatten(1, 2)
        rotary_positions = positions.repeat_interleave(3) if self.rotary_time else None
        mask = valid.flatten(1)
        x = x.masked_fill(~mask[..., None], 0)
        cond = self.clock(sinusoidal(1000 * tau, self.width)) + self.lang(language)
        keys = self.text(text)
        if drop is not None:
            first = torch.arange(keys.shape[1], device=y.device) == 0
            keys = torch.where(drop[:, None, None], self.null.to(keys.dtype), keys)
            text_valid = torch.where(drop[:, None], first, text_valid)
        for layer in self.blocks:
            x = layer(x, mask, keys, text_valid, cond, rotary_positions)
        h = self.norm(x).view(b, k, len(PARTS), self.width)
        v = torch.stack([layer(h[:, :, i]) for i, layer in enumerate(self.down)], 2)
        return v.masked_fill(~valid[..., None], 0)


class Duration(nn.Module):
    def __init__(self, text_dim, lang_dim=32, hidden=256):
        super().__init__()
        self.language = nn.Embedding(3, lang_dim)
        self.head = nn.Sequential(nn.Linear(text_dim + lang_dim, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))

    def forward(self, tokens, mask, language):
        pooled = tokens.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(torch.cat((pooled, self.language(language)), -1)).squeeze(-1)

    def lengths(self, tokens, mask, language, max_frames, min_frames=2):
        log_frames = self(tokens, mask, language)
        return log_frames.float().clamp(0, math.log1p(max_frames)).expm1().round().long().clamp(min_frames, max_frames)


def linear_path(y, noise, tau, valid):
    t = tau[:, None, None, None]
    return (noise.lerp(y, t).masked_fill(~valid[..., None], 0),
            (y - noise).masked_fill(~valid[..., None], 0))


def flow_training_pair(model, y, valid, tokens, text_valid, language, text_dropout, generator):
    noise = torch.randn(y.shape, device=y.device, generator=generator)
    tau = torch.rand(len(y), device=y.device, generator=generator)
    drop = torch.rand(len(y), device=y.device, generator=generator) < text_dropout
    path, velocity = linear_path(y, noise, tau, valid)
    predicted = model(path, tau, tokens, text_valid, language, valid, drop).float()
    return path, velocity, predicted, tau, drop


def velocity_loss(predicted, velocity, valid):
    error = (predicted - velocity).square().mean(-1)
    return part_mean(error.unbind(-1), valid.unbind(-1))


def flow_loss(model, y, valid, tokens, text_valid, language, text_dropout, generator):
    _, velocity, predicted, _, _ = flow_training_pair(
        model, y, valid, tokens, text_valid, language, text_dropout, generator
    )
    return velocity_loss(predicted, velocity, valid)


def guided_velocity(model, y, tau, tokens, mask, language, valid, scale):
    conditional = model(y, tau, tokens, mask, language, valid)
    if scale == 1:
        return conditional
    unconditional = model(y, tau, tokens, mask, language, valid,
                          torch.ones_like(language, dtype=torch.bool))
    return unconditional + scale * (conditional - unconditional)


def heun(field, noise, valid, steps):
    if steps < 1:
        raise ValueError("Heun steps must be positive")
    y = noise.masked_fill(~valid[..., None], 0)
    times = torch.linspace(0, 1, steps + 1, device=y.device)
    for i in range(steps):
        v0 = field(y, times[i].expand(len(y)))
        predictor = (y + v0 / steps).masked_fill(~valid[..., None], 0)
        v1 = field(predictor, times[i + 1].expand(len(y)))
        y = (y + (v0 + v1) / (2 * steps)).masked_fill(~valid[..., None], 0)
    return y


def duration_loss(model, tokens, mask, language, lengths):
    return F.smooth_l1_loss(model(tokens, mask, language).float(), lengths.float().log1p())
