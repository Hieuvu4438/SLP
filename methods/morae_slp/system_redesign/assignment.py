"""Symmetric matching, broadcast isolation, and sequence scorers for the Phoenix redesign."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..latent_flow.articulation_transport import broadcast_key
from ..core.data import load_pose, text_input, valid_frames
from ..core.layers import Transformer


def canonical(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


@dataclass
class Prompts:
    names: np.ndarray
    token_counts: np.ndarray
    languages: list[int]
    tokens: list[Tensor]


@dataclass
class Clips(Prompts):
    groups: np.ndarray
    sentences: np.ndarray
    lengths: np.ndarray
    coverage: np.ndarray
    poses: list[Tensor]

    def batch(self, ids, device, motion=None):
        motion = self.poses if motion is None else motion
        x = pad_sequence([motion[i] for i in ids], batch_first=True).to(device).float()
        lengths = torch.tensor([len(motion[i]) for i in ids], device=device)
        tokens = pad_sequence([self.tokens[i] for i in ids], batch_first=True).to(device).float()
        token_counts = torch.as_tensor(self.token_counts[ids], device=device)
        return x, lengths, tokens, valid_frames(token_counts, tokens.shape[1])


@torch.no_grad()
def encode_prompts(rows, encoder, device):
    names = np.asarray([str(item["name"]) for item in rows])
    if len(set(names)) != len(names):
        raise ValueError("Duplicate clip IDs")
    texts, languages = zip(*(text_input(item) for item in rows), strict=True)
    tokens = []
    for start in range(0, len(rows), 48):
        langs = torch.tensor(languages[start:start + 48], device=device)
        values, valid = encoder(list(texts[start:start + 48]), langs)
        tokens.extend(token[mask].half().cpu() for token, mask in zip(values, valid, strict=True))
    return Prompts(names, np.asarray([len(x) for x in tokens]), list(languages), tokens)


def load_clips(split, encoder, device, limit=None):
    rows = split.inputs[:limit]
    prompts = encode_prompts(rows, encoder, device)
    poses = [torch.from_numpy(load_pose(split, i)) for i in range(len(rows))]
    return Clips(
        **vars(prompts), groups=np.asarray([broadcast_key(name) for name in prompts.names]),
        sentences=np.asarray([canonical(row["text"]) for row in rows]),
        lengths=np.asarray([len(x) for x in poses]),
        coverage=np.asarray([row.get("gloss") is not None and bool(len(row["gloss"]))
                             for row in rows]),
        poses=poses,
    )


def broadcast_partitions(clips, seed):
    """Three teacher folds and separate reference-fit, calibration, and confirm broadcasts."""
    groups, counts = np.unique(clips.groups, return_counts=True)
    shuffled = np.random.default_rng(seed).permutation(len(groups))
    proportions = np.asarray([.20, .20, .20, .14, .11, .15])
    bins = [set() for _ in proportions]
    sizes = np.zeros_like(proportions)
    for i in sorted(shuffled, key=lambda i: -counts[i]):
        fold = int(np.argmin(sizes / proportions))
        bins[fold].add(groups[i])
        sizes[fold] += counts[i]
    return tuple(np.flatnonzero(np.isin(clips.groups, list(groups))) for groups in bins)


def disjoint_captions(clips, candidates, exclude):
    return candidates[~np.isin(clips.sentences[candidates], clips.sentences[exclude])]


def matched_pairs(clips, indices, seed, *, exact=False):
    """Disjoint clips with different captions, matched on length and gloss coverage.

    Prefer nearby caption lengths and lexical overlap within a narrow duration stratum.
    Prefer the same broadcast when available. Both assignments use the same true clips.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(indices)
    available = np.zeros(len(clips.names), dtype=bool)
    available[order] = True
    log_length = np.log(clips.lengths)
    words = [set(s.split()) for s in clips.sentences]
    output = []
    for i in order:
        if not available[i] or not words[i]:
            continue
        available[i] = False
        difference = np.abs(log_length - log_length[i])
        tokens = np.abs(clips.token_counts - clips.token_counts[i])
        eligible = np.flatnonzero(
            available & (clips.sentences != clips.sentences[i])
            & (clips.sentences != "") & (clips.coverage == clips.coverage[i])
            & (tokens <= 5) & (difference <= (0 if exact else np.log(1.2)))
        )
        if not len(eligible):
            continue
        overlap = np.asarray([len(words[i] & words[j]) / len(words[i] | words[j])
                              for j in eligible])
        cost = (difference[eligible] + .045 * tokens[eligible] - .18 * overlap
                - .075 * (clips.groups[eligible] == clips.groups[i]))
        j = int(eligible[np.argmin(cost + rng.uniform(0, 1e-6, len(cost)))])
        available[j] = False
        output.append((i, j))
    return np.asarray(output, dtype=np.int64).reshape(-1, 2)


def assignment_logit(scores):
    """[pairs, motion i/j, caption i/j] -> correct vs swapped log-odds."""
    return scores[:, 0, 0] - scores[:, 0, 1] + scores[:, 1, 1] - scores[:, 1, 0]


def oriented_bce(logit, target, swaps):
    """Present both caption orders. Swapping reflects the logit and the soft label."""
    return F.binary_cross_entropy_with_logits(torch.where(swaps, -logit, logit),
                                               torch.where(swaps, 1 - target, target))


def posterior_kl(logit, target):
    negative_entropy = torch.special.xlogy(target, target) + torch.special.xlogy(
        1 - target, 1 - target,
    )
    return (F.binary_cross_entropy_with_logits(logit, target, reduction="none")
            + negative_entropy).mean()


class WindowMatcher(nn.Module):
    """Token-to-window score with a learned null score and an explicit noise level."""

    def __init__(self, channels, text_dim, width=128, depth=3):
        super().__init__()
        self.motion = nn.Linear(channels, width)
        self.clock = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.temporal = Transformer(width, depth, 4, mlp_ratio=2)
        self.key = nn.Linear(width, width)
        self.query = nn.Linear(text_dim, width)
        self.null = nn.Linear(width, 1)
        self.scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, x, valid, tokens, text_valid, time):
        hidden = self.motion(x) + self.clock(torch.stack((time, time.square()), -1))[:, None]
        hidden = self.temporal(hidden, valid)[-1]
        # Pool four-frame windows without letting padding change the denominator.
        pad = (-hidden.size(1)) % 4
        hidden = F.pad(hidden, (0, 0, 0, pad)).unflatten(1, (-1, 4))
        mask = F.pad(valid, (0, pad)).unflatten(1, (-1, 4))
        count = mask.sum(2)
        windows = (hidden * mask[..., None]).sum(2) / count.clamp_min(1)[..., None]
        key = F.normalize(self.key(windows).float(), dim=-1)
        query = F.normalize(self.query(tokens).float(), dim=-1)
        evidence = torch.einsum("bld,bwd->blw", query, key) * self.scale.exp().clamp(max=30)
        evidence = evidence.masked_fill(~(count > 0)[:, None], -torch.inf)
        logits = torch.cat((evidence, self.null(query).float()), dim=-1)
        token_score = logits.logsumexp(-1) - (count.gt(0).sum(1) + 1).float().log()[:, None]
        return (token_score * text_valid).sum(1) / text_valid.sum(1)


class ConvMatcher(nn.Module):
    """Independent readout with local convolution and ordered quarter-clip pooling."""

    def __init__(self, channels, text_dim, width=128):
        super().__init__()
        self.motion = nn.Linear(channels, width)
        self.conv = nn.Conv1d(width, width, 5, padding=2)
        self.clock = nn.Linear(1, width)
        self.summary = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(),
                                     nn.Linear(width, width))
        self.text = nn.Sequential(nn.Linear(text_dim, width), nn.GELU(), nn.Linear(width, width))
        self.scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, x, valid, tokens, text_valid, time):
        h = (self.motion(x) + self.clock(time[:, None])[:, None]) * valid[..., None]
        h = F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        length = valid.sum(1)
        index = torch.arange(x.size(1), device=x.device)
        quarter = 4 * index[None] // length[:, None]
        weights = ((quarter[..., None] == torch.arange(4, device=x.device))
                   & valid[..., None]).to(h.dtype)
        ordered = torch.einsum("btq,btd->bqd", weights, h) / weights.sum(1).clamp_min(1)[..., None]
        motion = F.normalize(self.summary(ordered.flatten(1)).float(), dim=-1)
        pooled = (tokens * text_valid[..., None]).sum(1) / text_valid.sum(1, keepdim=True)
        text = F.normalize(self.text(pooled).float(), dim=-1)
        return (motion * text).sum(-1) * self.scale.exp().clamp(max=30)


def pair_logits(model, x, lengths, tokens, mask, times):
    """Compute all four scores in one batch. All tensors list clips in pair order."""
    size = len(x)
    partner = torch.arange(size, device=x.device) ^ 1
    valid = valid_frames(lengths, x.size(1))
    a, b = model(torch.cat((x, x)), torch.cat((valid, valid)),
                 torch.cat((tokens, tokens[partner])), torch.cat((mask, mask[partner])),
                 torch.cat((times, times))).chunk(2)
    return (a - b).reshape(-1, 2).sum(1)


def nuisance_features(clips, pairs):
    """Pair differences of match-only features. Exact equal length cancels all terms."""
    chars = np.asarray([len(s) for s in clips.sentences])
    words = np.asarray([len(s.split()) for s in clips.sentences])
    text = np.log1p(np.stack((clips.token_counts, chars, words), -1))
    length = np.log(clips.lengths)
    delta = length[pairs[:, :1]] - length[pairs[:, 1:]]
    change = text[pairs[:, 0]] - text[pairs[:, 1]]
    return np.concatenate([delta * change, delta * (text[pairs[:, 0]]**2
                                                   - text[pairs[:, 1]]**2)], -1)


def inverse_temperature(logits):
    if not len(logits) or not torch.isfinite(logits).all():
        raise ValueError("Calibration requires finite logits and at least one pair")
    candidates = torch.tensor([0., .0625, .125, .25, .5, .75, 1., 1.5, 2., 3., 4.])
    losses = F.softplus(-candidates[:, None] * logits.detach().cpu().reshape(1, -1)).mean(1)
    return float(candidates[losses.argmin()])


def assignment_scores(logits, temperature=1.):
    logits = logits.detach().float()
    if not len(logits) or not torch.isfinite(logits).all():
        raise ValueError("Evaluation requires finite logits and at least one pair")
    scaled = logits * temperature
    accuracy = (scaled.gt(0).float() + .5 * scaled.eq(0)).mean()
    return {"accuracy": float(accuracy), "raw_logloss": float(F.softplus(-logits).mean()),
            "logloss": float(F.softplus(-scaled).mean()), "inverse_temperature": temperature}
