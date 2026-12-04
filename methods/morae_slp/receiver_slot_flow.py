"""Monotonic occurrence timing and a local hand residual on a generated receiver."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from methods.morae_slp.proximal_transport import wrist_parents
from slp import geometry as G

PROXIMAL = [*range(24), *range(120, 133)]
JOINTS = 32


def hand_chart(pose, stats):
    """World wrists and local finger rotations, with the SMPL-X hand mean applied."""
    mean, scale, offset = stats
    raw = pose * scale + mean + offset
    body = G.aa_to_matrix(raw[..., :30].unflatten(-1, (10, 3)))
    world = wrist_parents(body) @ body[..., [8, 9], :, :]
    wrist = G.aa_to_quat(G.matrix_to_aa(world))
    local = G.aa_to_quat(raw[..., 30:120].unflatten(-1, (30, 3)))
    return G.sign_convention(torch.cat((wrist, local), dim=-2))


def write_chart(base, hand, stats):
    """Place the predicted wrist rotations under the unmodified receiver arms."""
    mean, scale, offset = stats
    x = (base[..., :30] * scale[:30] + mean[:30]).unflatten(-1, (10, 3))
    matrix = wrist_parents(G.aa_to_matrix(x)).transpose(-2, -1)
    relative = matrix @ G.quat_to_matrix(hand[..., :2, :])
    x = torch.cat((G.matrix_to_aa(relative), G.quat_to_aa(hand[..., 2:, :])), dim=-2)
    out = base.clone()
    out[..., 24:120] = (x.flatten(-2) - mean[24:120] - offset[24:120]) / scale[24:120]
    return out


def relative(target, base):
    return G.quat_to_aa(G.quat_product(target, G.quat_inverse(base)))


def apply(base, residual):
    return G.normalize(G.quat_product(G.aa_to_quat(residual), base))


def bounds_from_logits(logits, valid, uniform_share=.25):
    """Partition normalized clip time into strictly positive, ordered occurrence slots."""
    uniform = valid.float() / valid.sum(-1, keepdim=True).clamp_min(1)
    weights = logits.float().masked_fill(~valid, torch.finfo(torch.float32).min).softmax(-1)
    weights = weights * valid
    durations = uniform_share * uniform + (1. - uniform_share) * weights
    return F.pad(durations.cumsum(-1).clamp_max(1.), (1, 0))


def band_weights(bounds, supported, frames, temperature=.016):
    """Soft interior weights and local phases for the duration-constrained donor path."""
    time = (torch.arange(frames, device=bounds.device, dtype=bounds.dtype) + .5) / frames
    x = time[None, :, None]
    start, end = bounds[:, None, :-1], bounds[:, None, 1:]
    width = (end - start).clamp_min(1e-5)
    progress = ((x - start) / width).clamp(0., 1.)
    window = ((x - start) / temperature).sigmoid() - ((x - end) / temperature).sigmoid()
    edge = torch.minimum(progress, 1. - progress).clamp_min(0.)
    plateau = (edge * 4.).clamp_max(1.).mul(torch.pi / 2).sin().square()
    return progress, window * plateau * supported[:, None]


def slot_hint(base, donor, bounds, present):
    phase, w = band_weights(bounds, present, base.shape[1])
    coords = phase * (donor.shape[2] - 1)
    left = coords.long()
    right = (left + 1).clamp_max(donor.shape[2] - 1)
    batch = torch.arange(len(base), device=base.device)[:, None, None]
    slots = torch.arange(donor.shape[1], device=base.device)[None, None]
    a, b = (donor[batch, slots, p] for p in (left, right))
    q = G.normalize(a.lerp(G.align_sign(b, a), (coords - left)[..., None, None]))
    delta = relative(q, base[:, :, None])
    return (delta * w[..., None, None]).sum(dim=2), w.sum(dim=-1)


class TemporalStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                          nn.Linear(width, width))
            for _ in range(depth)
        ])
        self.temporal = nn.ModuleList([
            nn.Conv1d(width, width, kernel_size=5, dilation=d, padding=2 * d)
            for d in (1, 3, 6)[:depth]
        ])

    def forward(self, x):
        for channel, time in zip(self.layers, self.temporal, strict=True):
            x = x + channel(time(x.transpose(1, 2)).transpose(1, 2))
        return x


class ReceiverSlotFlow(nn.Module):
    def __init__(self, vocabulary, width=160):
        super().__init__()
        self.motion = nn.Linear(len(PROXIMAL) + 3, width)
        self.receiver = TemporalStack(width, 3)
        self.tokens = nn.Embedding(vocabulary, width, padding_idx=0)
        self.rank = nn.Linear(3, width)
        self.clock = nn.MultiheadAttention(width, 4, batch_first=True)
        self.duration = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.endpoint = nn.Linear(10 * JOINTS + width + 1, width)
        self.flow = TemporalStack(width, 3)
        self.time = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))
        self.out = nn.Linear(width, 3 * JOINTS)
        nn.init.zeros_(self.duration[-1].weight)
        nn.init.zeros_(self.duration[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def place(self, proximal, words, hide_motion=None):
        frames = proximal.shape[1]
        time = (torch.arange(frames, device=proximal.device) + .5) / frames
        positional = torch.stack((time, (2 * torch.pi * time).sin(), (2 * torch.pi * time).cos()), -1)
        h = self.receiver(self.motion(torch.cat((
            proximal, positional[None].expand(len(proximal), -1, -1)), dim=-1
        )))
        valid = words != 0
        n = valid.sum(-1, keepdim=True).clamp_min(1)
        index = (torch.arange(words.shape[-1], device=words.device) + .5) / n
        slot = self.tokens(words) + self.rank(
            torch.stack((index, (2 * torch.pi * index).sin(), (2 * torch.pi * index).cos()), -1)
        )
        keys = h if hide_motion is None else h * (~hide_motion)[:, None, None]
        obs, _ = self.clock(slot, keys, keys, need_weights=False)
        durations = self.duration(slot + obs).squeeze(-1)
        return h, bounds_from_logits(durations, valid)

    def endpoint_prediction(self, q, state, hint, support, h, t):
        x = self.endpoint(torch.cat((q.flatten(-2), state.flatten(-2),
                                     hint.flatten(-2), h, support[..., None]), dim=-1))
        f = t[:, None] * (torch.arange(1, 5, device=t.device) * torch.pi)
        emb = self.time(torch.cat((f.sin(), f.cos()), dim=-1))
        out = self.out(self.flow(x + emb[:, None])).float().unflatten(-1, (JOINTS, 3))
        return hint + support[..., None, None] * out
