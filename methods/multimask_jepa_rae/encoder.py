"""Joint–time transformer with skeletal bias and padding-safe attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .pose import MANUAL, PART_IDS, PARTS


def sinusoidal(positions, width):
    half = (width + 1) // 2
    frequencies = torch.exp(torch.arange(half, device=positions.device) *
                            (-math.log(10_000) / max(half - 1, 1)))
    phases = positions.float()[..., None] * frequencies
    return torch.cat((phases.sin(), phases.cos()), -1)[..., :width]


def mlp(width, dropout=0.0, ratio=4):
    return nn.Sequential(nn.Linear(width, ratio * width), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(ratio * width, width), nn.Dropout(dropout))


def rotary(value, positions):
    half = value.shape[-1] // 2
    freq = torch.exp(torch.arange(half, device=value.device) * (-math.log(10_000) / half))
    theta = positions.float()[:, None] * freq
    a, b = value.chunk(2, -1)
    c, s = theta.cos().to(value.dtype), theta.sin().to(value.dtype)
    return torch.cat((a * c - b * s, b * c + a * s), -1)


class Attention(nn.Module):
    def __init__(self, width, heads, dropout=0.0):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must be divisible by the number of heads")
        self.heads = heads
        self.dropout = dropout
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, query, source, keys, bias=None, compatible=None, queries=None, *, rotary_positions=None):
        q = self.q(query).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(source).unflatten(-1, (2, self.heads, -1)).unbind(-3)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        if rotary_positions is not None:
            q, k = rotary(q, rotary_positions), rotary(k, rotary_positions)
        allowed = keys[:, None, None, :]
        if compatible is not None:
            allowed = allowed & compatible[None, None, :, :]
        # A dummy key keeps softmax defined even for missing joints or padded rows.
        has_keys = allowed.any(-1, keepdim=True)
        dummy = torch.arange(source.shape[1], device=source.device) == 0
        allowed = allowed | (~has_keys & dummy)
        mask = allowed if bias is None else torch.where(allowed, bias[None].to(q.dtype),
                                                        float("-inf"))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0)
        h = self.out(h.transpose(1, 2).flatten(-2))
        available = has_keys[:, 0, :, 0]
        if queries is not None:
            available = available & queries
        return h.masked_fill(~available[..., None], 0)


class CrossBlock(nn.Module):
    def __init__(self, width, heads, dropout=0.0):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.source_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), mlp(width, dropout))
        self.attn = Attention(width, heads, dropout)

    def forward(self, x, source, keys, queries=None):
        x = x + self.attn(self.query_norm(x), self.source_norm(source), keys, queries=queries)
        x = x + self.ffn(x)
        return x if queries is None else x.masked_fill(~queries[..., None], 0)


class Positions(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.joint = nn.Embedding(len(MANUAL), width)
        self.part = nn.Embedding(len(PARTS), width)
        self.register_buffer("part_ids", torch.tensor(PART_IDS), persistent=False)

    def forward(self, patches):
        joint = self.joint.weight + self.part(self.part_ids)
        time = sinusoidal(torch.arange(patches, device=joint.device), joint.shape[-1])
        return time[:, None] + joint[None, :]


class GraphBlock(nn.Module):
    def __init__(self, width, heads, dropout, local, window, max_offset):
        super().__init__()
        self.spatial = Attention(width, heads, dropout)
        self.temporal = Attention(width, heads, dropout)
        self.spatial_norm = nn.LayerNorm(width)
        self.temporal_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), mlp(width, dropout))
        self.distance = nn.Embedding(5, heads)
        self.relation = nn.Embedding(9, heads)
        self.relative = nn.Embedding(2 * max_offset + 1, heads)
        for bias in (self.distance, self.relation, self.relative):
            nn.init.zeros_(bias.weight)
        self.local = local
        self.window = window
        self.max_offset = max_offset

    def forward(self, x, valid, graph):
        b, k, j, d = x.shape
        distances, parts = graph
        same = parts[:, None] == parts
        spatial_graph = same | (distances == 1) if self.local else None
        pair = parts[:, None] * len(PARTS) + parts
        bias = (self.distance(distances.clamp_max(4)) + self.relation(pair)).permute(2, 0, 1)
        h = self.spatial_norm(x).reshape(b * k, j, d)
        v = valid.reshape(b * k, j)
        x = x + self.spatial(h, h, v, bias, spatial_graph, v).view_as(x)

        times = torch.arange(k, device=x.device)
        delta = times[:, None] - times
        relation = delta.clamp(-self.max_offset, self.max_offset) + self.max_offset
        bias = self.relative(relation).permute(2, 0, 1)
        allowed = delta.abs() <= self.window if self.local else None
        h = self.temporal_norm(x).transpose(1, 2).reshape(b * j, k, d)
        v = valid.transpose(1, 2).reshape(b * j, k)
        x = x + self.temporal(h, h, v, bias, allowed, v).view(b, j, k, d).transpose(1, 2)
        return (x + self.ffn(x)).masked_fill(~valid[..., None], 0)


class JointTimeStack(nn.Module):
    def __init__(self, distances, width, heads, dropout, local_blocks, global_blocks,
                 local_window=8, relative_limit=64):
        super().__init__()
        self.blocks = nn.ModuleList(
            GraphBlock(width, heads, dropout, i < local_blocks, local_window, relative_limit)
            for i in range(local_blocks + global_blocks))
        self.register_buffer("distances", distances.clone())
        self.register_buffer("part_ids", torch.tensor(PART_IDS), persistent=False)
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x, valid):
        for block in self.blocks:
            x = block(x, valid, (self.distances, self.part_ids))
        return self.norm(x).masked_fill(~valid[..., None], 0)


def patch_views(mask, patch):
    return mask.unflatten(1, (-1, patch)).transpose(2, 3)


class Encoder(nn.Module):
    def __init__(self, distances, patch, width, **stack):
        super().__init__()
        self.patch = patch
        self.width = width
        self.body = nn.Linear(8 * patch, width)
        self.hands = nn.Linear(8 * patch, width)
        self.hidden = nn.Parameter(torch.zeros(width))
        self.missing = nn.Parameter(torch.zeros(width))
        self.positions = Positions(width)
        self.stack = JointTimeStack(distances, width, **stack)

    def forward(self, x, available, visible, valid):
        # Apply visibility before patch projection or any spatial or temporal mixing.
        available = available & valid[..., None]
        visible = visible & available
        safe = x.masked_fill(~visible[..., None], 0)
        safe = safe.unflatten(1, (-1, self.patch)).transpose(2, 3).flatten(-2)
        a, o = patch_views(available, self.patch), patch_views(visible, self.patch)
        stem = torch.cat((safe, o.to(safe.dtype), a.to(safe.dtype)), -1)
        h = torch.cat((self.body(stem[:, :, PARTS[0]]), self.hands(stem[:, :, 10:])), 2)
        observed, context = a.any(-1), o.any(-1)
        h = torch.where((observed & ~context)[..., None], self.hidden.to(h.dtype), h)
        h = h + (~observed[..., None]).to(h.dtype) * self.missing.to(h.dtype)
        h = h + self.positions(h.shape[1]).to(h.dtype)
        frames = valid.unflatten(1, (-1, self.patch)).any(-1)
        # Real but missing joints remain identifiable tokens, with no values from raw pose.
        real = frames[..., None].expand_as(observed)
        return self.stack(h.masked_fill(~real[..., None], 0), real)
