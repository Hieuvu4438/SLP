"""Local lexical evidence and monotonic segment decoding for a proposed gloss list."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods.morae_slp.receiver_slot_flow import TemporalStack


class LocalGlossEvidence(nn.Module):
    """Score candidates at each motion frame without an ordinal or caption shortcut."""

    def __init__(self, input_width: int, vocabulary: int, width: int = 128):
        super().__init__()
        self.motion = nn.Linear(2 * input_width, width)
        self.temporal = TemporalStack(width, 2)
        self.gloss = nn.Embedding(vocabulary, width, padding_idx=0)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, pose, words):
        delta = torch.cat((torch.zeros_like(pose[:, :1]), pose.diff(dim=1)), dim=1)
        features = self.motion(torch.cat((pose, delta), dim=-1))
        features = self.output_norm(self.temporal(features))
        return 8 * (F.normalize(features, dim=-1) @ F.normalize(self.gloss(words), dim=-1).transpose(1, 2))


def normalized_phases(length):
    return (np.arange(length) + .5) / length


def frame_occurrence(boundaries, frames):
    return np.searchsorted(boundaries[1:-1], normalized_phases(frames), side="right")


def gloss_loss(scores, words, boundaries):
    """Sum probability over occurrences sharing the target gloss."""
    time = (torch.arange(scores.shape[1], dtype=boundaries.dtype, device=scores.device) + .5) / scores.shape[1]
    current = (time[None, :, None] >= boundaries[:, None, 1:-1]).sum(dim=-1)
    correct = words.gather(1, current)
    positive = words[:, None] == correct[..., None]
    allowed = words[:, None] > 0
    z = scores.float()
    total = z.masked_fill(~allowed, -torch.inf).logsumexp(-1)
    joint = z.masked_fill(~(positive & allowed), -torch.inf).logsumexp(-1)
    confidence = (time[None, :, None] - boundaries[:, None]).abs().amin(-1)
    weight = .35 + .65 * (confidence * scores.shape[1] / 1.5).clamp(max=1.)
    return ((total - joint) * weight).sum() / weight.sum()


def duration_ratios(words, bounds, vocabulary):
    """Estimate word length as a ratio of the equal-share duration, with shrinkage."""
    count = np.count_nonzero(words, axis=1)
    ratio = np.clip(np.diff(bounds, axis=-1) * count[:, None], .10, 4.0)
    mask = words > 0
    ids = words[mask]
    num = np.bincount(ids, minlength=vocabulary)
    sums = np.bincount(ids, weights=np.log(ratio[mask]), minlength=vocabulary)
    return np.exp(sums / (num + 20)), num


def segmental_decode(evidence, ratios, *, motion_weight, drop_cost=None):
    """Return boundaries in frame units, retaining zero-width slots for skipped words."""
    frames, count = evidence.shape
    if frames < 1 or count < 1 or len(ratios) != count or (count > frames and drop_cost is None):
        raise ValueError("A feasible frame grid and a duration ratio per candidate are required")
    ideal = ratios * frames / ratios.sum()
    grid = np.arange(frames + 1)
    elapsed = grid[None, :] - grid[:, None]
    nonempty = elapsed > 0
    log_elapsed = np.log(elapsed.clip(min=1))
    average = frames / count
    cumulative = np.pad(np.cumsum(evidence, axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    dp = np.full(frames + 1, -np.inf)
    dp[0] = 0
    parents = []
    for i in range(count):
        total = cumulative[None, :, i] - cumulative[:, None, i]
        motion = motion_weight * total / average
        duration = -.75 * (log_elapsed - np.log(ideal[i])) ** 2
        candidates = np.where(nonempty, dp[:, None] + motion + duration, -np.inf)
        if drop_cost is not None:
            candidates[grid, grid] = dp - drop_cost
        parent = np.argmax(candidates, axis=0)
        dp = candidates[parent, grid]
        parents.append(parent)
    if not np.isfinite(dp[-1]):
        raise ValueError("No monotonic alignment reaches the end of the clip")
    path = [frames]
    for parent in reversed(parents):
        path.append(int(parent[path[-1]]))
    return np.asarray(path[::-1], dtype=np.int64)
