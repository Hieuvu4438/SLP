"""Deterministic part bottleneck and pose decoder on frozen clean features."""

import torch
from torch import nn

from .encoder import CrossBlock, JointTimeStack, Positions, patch_views
from .pose import MANUAL, PARTS, Standardizer


class Compressor(nn.Module):
    def __init__(self, width, latent_dim, heads):
        super().__init__()
        self.query = nn.Embedding(3, width)
        self.pool = nn.ModuleList(CrossBlock(width, heads) for _ in range(2))
        self.project = nn.ModuleList(nn.Linear(width, latent_dim) for _ in range(2))

    def forward(self, h, observed):
        b, k, _, width = h.shape
        slots = []
        for i, s in enumerate(PARTS):
            model = int(i > 0)
            source = h[:, :, s].reshape(b * k, -1, width)
            keys = observed[:, :, s].reshape(b * k, -1)
            keep = keys.any(-1, keepdim=True)
            q = self.query.weight[i].expand(b * k, 1, width)
            pooled = self.pool[model](q, source, keys, keep)
            z = self.project[model](pooled[:, 0]).masked_fill(~keep, 0)
            slots.append(z.reshape(b, k, -1))
        return torch.stack(slots, 2)


class Decoder(nn.Module):
    def __init__(self, distances, patch, latent_dim, width, heads, dropout,
                 local_blocks, global_blocks, local_window=8, relative_limit=64):
        super().__init__()
        self.patch = patch
        self.lift = nn.ModuleList(nn.Linear(latent_dim, width) for _ in PARTS)
        self.positions = Positions(width)
        self.expand = CrossBlock(width, heads, dropout)
        self.stack = JointTimeStack(distances, width, heads, dropout, local_blocks, global_blocks,
                                    local_window, relative_limit)
        self.heads = nn.ModuleList(nn.Linear(width, patch * 6) for _ in range(2))

    def forward(self, z, frame_valid, part_valid=None):
        b, k, _, _ = z.shape
        patch_valid = frame_valid.unflatten(1, (-1, self.patch)).any(-1)
        if part_valid is None:
            part_valid = patch_valid[..., None].expand(-1, -1, len(PARTS))
        real = patch_valid[..., None].expand(-1, -1, len(MANUAL))
        tokens = torch.stack([layer(z[:, :, i]) for i, layer in enumerate(self.lift)], 2)
        q = self.positions(k).expand(b, -1, -1, -1)
        h = self.expand(q.flatten(0, 1), tokens.flatten(0, 1), part_valid.flatten(0, 1),
                        real.flatten(0, 1)).unflatten(0, (b, k))
        h = self.stack(h, real)
        pose = torch.cat((self.heads[0](h[:, :, PARTS[0]]),
                          self.heads[1](h[:, :, PARTS[0].stop:])), 2)
        x = pose.unflatten(-1, (self.patch, 6)).transpose(2, 3).flatten(1, 2)
        return x.masked_fill(~frame_valid[..., None, None], 0)


class Codec(nn.Module):
    def __init__(self, encoder, distances, latent_dim, compressor_heads, decoder):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.compressor = Compressor(encoder.width, latent_dim, compressor_heads)
        self.decoder = Decoder(distances, encoder.patch, latent_dim, **decoder)
        self.stats = Standardizer((len(PARTS), latent_dim))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, x, available, valid):
        with torch.no_grad():
            h = self.encoder(x, available, available, valid)
        observed = patch_views(available, self.encoder.patch).any(-1)
        z = self.compressor(h, observed)
        part_valid = torch.stack([observed[:, :, s].any(-1) for s in PARTS], -1)
        return z, part_valid

    def forward(self, x, available, valid, noise_std=0.0, generator=None):
        z, mask = self.encode(x, available, valid)
        if noise_std:
            noise = torch.randn(z.shape, device=z.device, generator=generator) * noise_std
            z = self.stats.inverse(self.stats(z) + noise).masked_fill(~mask[..., None], 0)
        return self.decoder(z, valid, mask)
