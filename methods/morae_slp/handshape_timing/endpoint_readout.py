"""Matched decoder factorization and empirical endpoint corruption."""

from __future__ import annotations

import torch
from torch import nn

from ..core.autoencoder import MotionDecoder
from .receiver_slot_flow import PROXIMAL


class EndpointReadout(nn.Module):
    """Both arms have the same trainable modules, and only the body routes differ."""

    def __init__(self, axes, factored, width=192, depth=3):
        super().__init__()
        self.factored = factored
        self.context = axes.shape[0] - axes.shape[1]
        extra = torch.linalg.qr(axes, mode="complete").Q[:, axes.shape[1]:]
        self.register_buffer("chart", torch.cat((extra, axes), dim=1))
        self.register_buffer("body_mask", torch.arange(axes.shape[0]) < self.context)
        self.body = MotionDecoder(axes.shape[0], width, depth, 6, out_dim=len(PROXIMAL))
        self.hands = MotionDecoder(axes.shape[0], width, depth, 6, out_dim=96)

    def coordinates(self, latent):
        return latent @ self.chart

    def decode_chart(self, chart, valid):
        body_in = chart * self.body_mask if self.factored else chart
        p = self.body(body_in, valid).float()
        h = self.hands(chart, valid).float()
        return torch.cat((p[..., :24], h, p[..., 24:]), dim=-1) * valid[..., None]

    def forward(self, latent, valid):
        return self.decode_chart(self.coordinates(latent), valid)


def perturb_from_bank(bank, indices, family, rng):
    """Independent clips provide the noise. Marginal sampling breaks all joint structure."""
    chosen = torch.randint(len(bank), (len(indices),), generator=rng, device=bank.device)
    if family != "marginal":
        return bank[chosen] if family == "empirical" else torch.zeros_like(bank[chosen])
    shape = (len(indices), *bank.shape[1:])
    clip = torch.randint(len(bank), shape, generator=rng, device=bank.device)
    phase = torch.arange(shape[1], device=bank.device)[None, :, None]
    channel = torch.arange(shape[2], device=bank.device)[None, None, :]
    return bank[clip, phase, channel]
