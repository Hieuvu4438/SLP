"""Pure masked latent prediction with an EMA encoder."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import CrossBlock, Positions, patch_views
from .pose import PART_IDS, part_mean, part_per_sample, weight_mean


def pack(mask):
    """Pack true positions into one padded index row per clip."""
    rows, cols = mask.nonzero(as_tuple=True)
    sizes = mask.sum(1)
    length = max(1, int(sizes.max()))
    indices = mask.new_zeros((mask.shape[0], length), dtype=torch.long)
    index = torch.arange(len(rows), device=mask.device) - (sizes.cumsum(0) - sizes)[rows]
    indices[rows, index] = cols
    return indices, torch.arange(length, device=mask.device) < sizes[:, None]


def gather(h, index):
    return h.gather(1, index[..., None].expand(-1, -1, h.shape[-1]))


class Predictor(nn.Module):
    def __init__(self, encoder_width, width, heads, blocks, dropout):
        super().__init__()
        self.key = nn.Linear(encoder_width, width)
        self.query = nn.Parameter(torch.zeros(width))
        self.positions = Positions(width)
        self.blocks = nn.ModuleList(CrossBlock(width, heads, dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, encoder_width))

    def forward(self, h, visible, target):
        source, source_valid = pack(visible.flatten(1))
        index, target_valid = pack(target.flatten(1))
        pos = self.positions(h.shape[1]).flatten(0, 1)
        queries = pos[index] + self.query
        keys = self.key(gather(h.flatten(1, 2), source))
        for block in self.blocks:
            queries = block(queries, keys, source_valid, target_valid)
        return self.head(queries), index, target_valid


class JEPA(nn.Module):
    def __init__(self, encoder, **predictor):
        super().__init__()
        self.online = encoder
        self.teacher = copy.deepcopy(encoder).eval().requires_grad_(False)
        self.predictor = Predictor(encoder.width, **predictor)
        self.register_buffer("part_ids", torch.tensor(PART_IDS), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, step, total_steps, start, end=1.0):
        fraction = (step - 1) / max(total_steps - 1, 1)
        momentum = end - (end - start) * 0.5 * (1 + math.cos(math.pi * fraction))
        for ema, online in zip(self.teacher.parameters(), self.online.parameters(), strict=True):
            ema.lerp_(online, 1 - momentum)
        return momentum

    def forward(self, x, batch, visible, *, diagnostic=False):
        patch = self.online.patch
        available = batch.available
        target_frames = available & ~visible
        vp = patch_views(visible, patch).any(-1)
        tp = patch_views(target_frames, patch).any(-1) & ~vp
        t = patch_views(target_frames, patch)
        weights = patch_views(batch.confidence * target_frames, patch).sum(-1)
        weights = weights / t.sum(-1).clamp_min(1)
        with torch.no_grad():
            teacher = self.teacher(x, available, available, batch.valid).float()
            teacher = F.layer_norm(teacher, (teacher.shape[-1],), eps=1e-6)
        h = self.online(x, available, visible, batch.valid)
        prediction, index, sample_mask = self.predictor(h, vp, tp)
        reference = gather(teacher.flatten(1, 2), index)
        w = weights.flatten(1).gather(1, index) * sample_mask
        p = self.part_ids[index % len(PART_IDS)]
        wp = [w * (p == part) for part in range(3)]

        def loss_fn(value):
            error = F.smooth_l1_loss(value.float(), reference, reduction="none").mean(-1)
            return part_mean([error] * 3, wp)

        error = F.smooth_l1_loss(prediction.float(), reference, reduction="none").mean(-1)
        samples, active = part_per_sample([error] * 3, wp)
        loss = weight_mean(samples, active, 0)[0]
        if not diagnostic:
            return loss, samples.detach()
        # Baseline only visible context values are shuffled; the target coordinates stay fixed.
        exchanged = vp & vp.roll(1, 0) if len(vp) > 1 else torch.zeros_like(vp)
        shuffled_keys = torch.where(exchanged[..., None], h.roll(1, 0), h)
        shuffled, _, _ = self.predictor(shuffled_keys, vp, tp)
        mean = (reference * w[..., None]).sum((0, 1)) / w.sum().clamp_min(1)
        position_valid = patch_views(available, patch).any(-1)[..., None]
        average = (teacher * position_valid).sum(0) / position_valid.sum(0).clamp_min(1)
        features = (teacher - average).masked_fill(~position_valid, 0)
        repeated = position_valid.sum(0) > 1
        features = features.masked_fill(~repeated, 0)
        observed = (position_valid & repeated).sum().clamp_min(1)
        variance = features.square().sum() / (observed * features.shape[-1])
        return loss, samples.detach(), {"shuffled": loss_fn(shuffled),
                                        "shuffled_visible_fraction": exchanged.sum() / vp.sum().clamp_min(1),
                                        "constant": loss_fn(mean.expand_as(reference)),
                                        "same_position_variance": variance}
