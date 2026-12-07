"""Transformer and joint-time graph blocks with RoPE and padding-safe attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def rope_cache(length: int, head_dim: int, device, dtype=torch.float32) -> tuple[Tensor, Tensor]:
    if head_dim % 2:
        raise ValueError("Rotary attention needs an even head dimension")
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    phase = torch.outer(torch.arange(length, device=device).float(), inv)
    return phase.cos().to(dtype), phase.sin().to(dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [B, H, T, Dh]; rotates interleaved channel pairs (matches SignRAE/MoRAE)."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


def key_mask(valid: Tensor | None) -> Tensor | None:
    """[B, T] True = real frame -> SDPA boolean mask [B, 1, 1, T] (True = may attend)."""
    return None if valid is None else valid[:, None, None, :]


class Attention(nn.Module):
    """Multi-head self-attention. ``inner`` may differ from ``dim`` (3072 on 768-D compressor)."""

    def __init__(self, dim: int, heads: int, inner: int | None = None, rope: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        inner = inner or dim
        if inner % heads:
            raise ValueError(f"attention width {inner} is not divisible by {heads} heads")
        self.heads = heads
        self.head_dim = inner // heads
        self.rope = rope
        self.dropout = dropout
        if rope and self.head_dim % 2:
            raise ValueError("Rotary attention needs an even head dimension")
        self.qkv = nn.Linear(dim, 3 * inner)
        self.proj = nn.Linear(inner, dim)

    def forward(self, x: Tensor, valid: Tensor | None) -> Tensor:
        b, t, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.rope:
            cos, sin = rope_cache(t, self.head_dim, x.device, q.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_mask(valid), dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(out.transpose(1, 2).reshape(b, t, -1))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int):
        super().__init__()
        if dim % heads:
            raise ValueError(f"width {dim} is not divisible by {heads} heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(context_dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, context: Tensor, context_valid: Tensor) -> Tensor:
        b, t, _ = x.shape
        q = self.q(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.kv(context)
            .reshape(b, context.shape[1], 2, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask(context_valid))
        return self.proj(out.transpose(1, 2).reshape(b, t, -1))


class Block(nn.Module):
    """Pre-LN Transformer block (attention + GELU MLP)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, rope: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, rope=rope)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid: Tensor | None) -> Tensor:
        x = x + self.drop(self.attn(self.norm1(x), valid))
        return x + self.drop(self.mlp(self.norm2(x)))


class Transformer(nn.Module):
    """Stack of blocks returning every block output (for last-four-layer feature sum)."""

    def __init__(self, dim: int, depth: int, heads: int, mlp_ratio: float = 4.0,
                 rope: bool = True, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(dim, heads, mlp_ratio, rope, dropout) for _ in range(depth)
        )

    def forward(self, x: Tensor, valid: Tensor | None) -> list[Tensor]:
        hidden = []
        for block in self.blocks:
            x = block(x, valid)
            hidden.append(x)
        return hidden


def init_weights(module: nn.Module) -> None:
    """Truncated-normal linear weights and zero biases (ViT / I-JEPA initialization)."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm) and m.elementwise_affine:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def sinusoidal_table(length: int, dim: int) -> Tensor:
    pe = torch.zeros(length, dim)
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div[: dim // 2])
    return pe


def masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    """Mean of values [B, T, ...] over valid mask [B, T] (all trailing dims averaged too)."""
    while valid.dim() < values.dim():
        valid = valid.unsqueeze(-1)
    weight = valid.to(values.dtype).expand_as(values)
    return (values * weight).sum() / weight.sum().clamp_min(1)


# --------------------------------------------------------------------------- R2 Joint-Time Graph
_MANUAL_PART_IDS = [0] * 10 + [1] * 15 + [2] * 15


class SafeGraphAttention(nn.Module):
    """Padding-safe multi-head attention with optional additive bias & compatibility mask."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must be divisible by heads")
        self.heads = heads
        self.dropout = dropout
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, query: Tensor, source: Tensor, keys: Tensor,
                bias: Tensor | None = None, compatible: Tensor | None = None,
                queries: Tensor | None = None) -> Tensor:
        q = self.q(query).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(source).unflatten(-1, (2, self.heads, -1)).unbind(-3)
        k, v = k.transpose(1, 2), v.transpose(1, 2)

        allowed = keys[:, None, None, :]
        if compatible is not None:
            allowed = allowed & compatible[None, None, :, :]
        has_keys = allowed.any(-1, keepdim=True)
        dummy = torch.arange(source.shape[1], device=source.device) == 0
        allowed = allowed | (~has_keys & dummy)
        if bias is None:
            mask = allowed
        else:
            mask = torch.where(allowed, bias[None].to(q.dtype), float("-inf"))
        h = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        h = self.out(h.transpose(1, 2).flatten(-2))
        available = has_keys[:, 0, :, 0]
        if queries is not None:
            available = available & queries
        return h.masked_fill(~available[..., None], 0.0)


class GraphBlock(nn.Module):
    """Factorized spatial (40 joints) + temporal (K patches) block with skeletal & relative bias."""

    def __init__(self, width: int, heads: int, dropout: float, local: bool,
                 window: int = 8, max_offset: int = 64, mlp_ratio: float = 4.0):
        super().__init__()
        self.spatial = SafeGraphAttention(width, heads, dropout)
        self.temporal = SafeGraphAttention(width, heads, dropout)
        self.spatial_norm = nn.LayerNorm(width)
        self.temporal_norm = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )
        self.distance = nn.Embedding(5, heads)
        self.relation = nn.Embedding(9, heads)
        self.relative = nn.Embedding(2 * max_offset + 1, heads)
        for emb in (self.distance, self.relation, self.relative):
            nn.init.zeros_(emb.weight)
        self.local = local
        self.window = window
        self.max_offset = max_offset

    def forward(self, x: Tensor, valid: Tensor, distances: Tensor, parts: Tensor) -> Tensor:
        b, k, j, d = x.shape
        same = parts[:, None] == parts
        spatial_graph = (same | (distances == 1)) if self.local else None
        pair = parts[:, None] * 3 + parts
        sbias = (self.distance(distances.clamp_max(4)) + self.relation(pair)).permute(2, 0, 1)
        h = self.spatial_norm(x).reshape(b * k, j, d)
        v = valid.reshape(b * k, j)
        x = x + self.spatial(h, h, v, sbias, spatial_graph, v).view_as(x)

        times = torch.arange(k, device=x.device)
        delta = times[:, None] - times
        rel = delta.clamp(-self.max_offset, self.max_offset) + self.max_offset
        tbias = self.relative(rel).permute(2, 0, 1)
        allowed = (delta.abs() <= self.window) if self.local else None
        h = self.temporal_norm(x).transpose(1, 2).reshape(b * j, k, d)
        v = valid.transpose(1, 2).reshape(b * j, k)
        x = x + self.temporal(h, h, v, tbias, allowed, v).view(b, j, k, d).transpose(1, 2)
        return (x + self.ffn(x)).masked_fill(~valid[..., None], 0.0)


class JointTimeStack(nn.Module):
    """2 local + 4 global GraphBlocks over [B, K, 40, D]."""

    def __init__(self, distances: Tensor, width: int = 192, heads: int = 6,
                 dropout: float = 0.0, local_blocks: int = 2, global_blocks: int = 4,
                 local_window: int = 8, relative_limit: int = 64, mlp_ratio: float = 4.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            GraphBlock(
                width, heads, dropout, local=(i < local_blocks),
                window=local_window, max_offset=relative_limit, mlp_ratio=mlp_ratio,
            )
            for i in range(local_blocks + global_blocks)
        )
        self.register_buffer("distances", distances.clone().long())
        self.register_buffer("part_ids", torch.tensor(_MANUAL_PART_IDS, dtype=torch.long),
                             persistent=False)
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x, valid, self.distances, self.part_ids)
        return self.norm(x).masked_fill(~valid[..., None], 0.0)
