"""Text-to-latent trajectory with a soft, partly monotonic attention prior."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def phase(mask: Tensor) -> Tensor:
    """Relative token centres. Only the requested length is available at inference."""
    return (mask.float().cumsum(1) - 0.5) / mask.sum(1, keepdim=True).clamp_min(1)


def smooth(x: Tensor, mask: Tensor, radius: int) -> Tensor:
    """Gaussian smoothing normalized over real positions only."""
    if radius < 0:
        raise ValueError("negative smoothing radius")
    m = mask.unsqueeze(-1).float()
    if not radius:
        return x * m
    kernel = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (kernel / (radius / 2)) ** 2).view(1, 1, -1)

    def convolve(v):
        return (
            F.conv1d(v.transpose(1, 2).reshape(-1, 1, v.shape[1]), kernel, padding=radius)
            .view(v.shape[0], -1, v.shape[1])
            .transpose(1, 2)
        )

    return m * convolve(x.float() * m) / convolve(m).clamp_min(1e-6)


class PhasePlanner(nn.Module):
    """Variable-length conditional mean in standardized codec space."""

    def __init__(
        self,
        text_dim: int,
        latent_dim: int,
        width: int = 192,
        heads: int = 6,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.heads = heads
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.query = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width))
        self.lang = nn.Embedding(3, width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    3 * width,
                    dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ]
        )
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def forward(self, text, text_mask, lang, mask):
        u = phase(mask)
        phi = u[..., None] * torch.arange(1, 9, device=u.device) * math.pi
        n = mask.sum(1, keepdim=True).float().clamp_min(1).log().expand_as(u)
        q = (
            self.query(torch.cat([u[..., None], n[..., None], phi.sin(), phi.cos()], dim=-1))
            + self.lang(lang)[:, None]
        )
        memory = self.text(text)
        # Leave half the heads unrestricted to allow reordering and non-lexical cues.
        bias = (u[:, :, None] - phase(text_mask)[:, None, :]).square()
        strength = (torch.arange(self.heads, device=u.device) < self.heads // 2).float() * (
            -0.5 / 0.14**2
        )
        bias = (bias[:, None] * strength[None, :, None, None]).masked_fill(
            ~text_mask[:, None, None, :], -torch.inf
        )
        h = q + self.attn(q, memory, memory, attn_mask=bias.flatten(0, 1), need_weights=False)[0]
        for block in self.blocks:
            h = block(h, src_key_padding_mask=~mask)
        return self.readout(h) * mask.unsqueeze(-1)


def combine_trajectories(sample, plan, mask, *, strength, radius):
    """Keep the local dynamics of one draw while replacing part of its slow trajectory."""
    return sample + strength * smooth(plan - sample, mask, radius)
