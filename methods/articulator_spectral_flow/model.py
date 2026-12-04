"""Factorized motion attention with a shared flow clock and token-level text."""

import math

import torch
from torch import Tensor, nn

from .representation import PART_CHANNELS, WIDTH
from .spectral import SpectralGrid


def sinusoid(coordinates: Tensor, width: int) -> Tensor:
    omega = torch.exp(
        -math.log(10_000) * torch.arange(width // 2, device=coordinates.device) / (width // 2)
    )
    phase = coordinates.float()[..., None] * omega
    return torch.cat((phase.cos(), phase.sin()), dim=-1)


class MotionBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.temporal = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.spatial = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * width, width),
        )
        self.modulation = nn.Linear(width, 2 * width)

    def forward(self, x: Tensor, mask: Tensor, clock: Tensor, text: Tensor, text_mask: Tensor):
        batch, frames, parts, width = x.shape
        scale, shift = self.modulation(clock).chunk(2, dim=-1)
        time = self.norms[0](x) * (1 + scale[:, None, None]) + shift[:, None, None]
        time = time.transpose(1, 2).reshape(batch * parts, frames, width)
        pad = ~mask.repeat_interleave(parts, dim=0)
        time = self.temporal(time, time, time, key_padding_mask=pad, need_weights=False)[0]
        x = x + time.reshape(batch, parts, frames, width).transpose(1, 2)
        part = self.norms[1](x).reshape(batch * frames, parts, width)
        x = x + self.spatial(part, part, part, need_weights=False)[0].reshape_as(x)
        query = self.norms[2](x).reshape(batch, frames * parts, width)
        x = x + self.cross(query, text, text, key_padding_mask=~text_mask, need_weights=False)[0].reshape_as(x)
        return (x + self.ff(self.norms[3](x))).masked_fill(~mask[..., None, None], 0)


class SpectralDiT(nn.Module):
    MODES = ("flat", "parts", "temporal", "spectral")

    def __init__(self, mode: str, text_dim: int, width: int, depth: int, heads: int,
                 dropout: float, event_gate: bool = False):
        super().__init__()
        if mode not in self.MODES or width % 2 or width % heads or depth < 1:
            raise ValueError("invalid denoiser mode, width, heads, or depth")
        self.mode = mode
        self.width = width
        self.parts = (tuple(range(WIDTH)),) if mode == "flat" else PART_CHANNELS
        self.inputs = nn.ModuleList(nn.Linear(len(part), width) for part in self.parts)
        self.outputs = nn.ModuleList(nn.Linear(width, len(part)) for part in self.parts)
        order = [channel for part in self.parts for channel in part]
        self.register_buffer("channel_order", torch.tensor(order).argsort(), persistent=False)
        self.part_embedding = nn.Parameter(torch.randn(len(self.parts), width) * .02)
        self.band_embedding = nn.Parameter(torch.randn(2, width) * .02)
        self.text = nn.Linear(text_dim, width)
        self.null_text = nn.Parameter(torch.zeros(width))
        self.language = nn.Embedding(3, width)
        self.clock = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.length_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.blocks = nn.ModuleList(MotionBlock(width, heads, dropout) for _ in range(depth))
        self.exchange = nn.Linear(width, width)
        self.detail_gate = nn.Linear(width, 1) if event_gate else None
        if self.detail_gate is not None:
            if mode not in {"temporal", "spectral"}:
                raise ValueError("event gating requires a detail stream")
            nn.init.zeros_(self.detail_gate.weight)
            nn.init.zeros_(self.detail_gate.bias)
        self.norm = nn.LayerNorm(width)
        for head in self.outputs:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def condition(self, text: Tensor, text_mask: Tensor, language: Tensor):
        tokens = self.text(text) + self.language(language)[:, None]
        pooled = tokens.masked_fill(~text_mask[..., None], 0).sum(1) / text_mask.sum(1, keepdim=True)
        return tokens, self.length_head(pooled).squeeze(-1)

    def uncondition(self, text: Tensor, drop: Tensor) -> Tensor:
        return torch.where(drop[:, None, None], self.null_text.to(text), text)

    def _embed(self, x: Tensor, seconds: Tensor, band: int) -> Tensor:
        parts = torch.stack([linear(x[..., channels]) for channels, linear in zip(self.parts, self.inputs)], dim=2)
        loc = sinusoid(seconds * 24, self.width).to(parts)
        return parts + self.part_embedding.to(parts) + self.band_embedding[band].to(parts) + loc[:, :, None]

    def _head(self, x: Tensor, gate=None) -> Tensor:
        x = self.norm(x)
        gain = 1 if gate is None else .5 + gate(x).sigmoid()
        parts = [linear(x[:, :, i]) for i, linear in enumerate(self.outputs)]
        if gate is not None:
            parts = [values * gain[:, :, i] for i, values in enumerate(parts)]
        return torch.cat(parts, dim=-1).index_select(-1, self.channel_order)

    def forward(self, x: Tensor, t: Tensor, text: Tensor, text_mask: Tensor,
                lengths: Tensor, fps: Tensor, mask: Tensor, grid: SpectralGrid | None = None) -> Tensor:
        clock = self.clock(sinusoid(t * 1000, self.width))
        sec = (torch.arange(x.shape[1], device=x.device) + .5) / fps[:, None]
        if grid is None:
            tokens = self._embed(x, sec, 0)
            for block in self.blocks:
                tokens = block(tokens, mask, clock, text, text_mask)
            return self._head(tokens).float().masked_fill(~mask[..., None], 0)

        coarse, detail = grid.split(x)
        coarse_sec = (torch.arange(coarse.shape[1], device=x.device) + .5)
        coarse_sec = coarse_sec * lengths[:, None] / (fps * grid.low_lengths)[:, None]
        # Change feature amplitudes for network input only. The flow remains isometric.
        ratio = (grid.low_lengths.float() / lengths).sqrt()[:, None, None]
        low = self._embed(coarse * ratio, coarse_sec, 0)
        high = self._embed(detail, sec, 1)
        for block in self.blocks:
            low_to_high = grid.interpolate(low, grid.low_lengths, lengths, x.shape[1])
            high_to_low = grid.interpolate(high, lengths, grid.low_lengths, coarse.shape[1])
            low = block(low + self.exchange(high_to_low), grid.low_mask, clock, text, text_mask)
            high = block(high + self.exchange(low_to_high), mask, clock, text, text_mask)
        detail = self._head(high, self.detail_gate)
        return grid.merge(self._head(low).float() / ratio, detail.float())
