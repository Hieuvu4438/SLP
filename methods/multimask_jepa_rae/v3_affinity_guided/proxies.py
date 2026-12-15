"""Fitted differentiable proxies on the online clean representation (protocol 07 §4.5).

Method C caches frozen latents for the flow, so no true downstream gradient reaches the encoder.
DGA is therefore measured only against two *fitted, frozen* proxy heads on the measured online
encoder ``E_theta`` (not the EMA teacher):

* ``P_geo``: per-joint ridge readout ``192 -> 2 x 6`` (patch 2) fitted in closed form on train
  clips, scored with the physical codec geometry components (rotation geodesic, wrist-local
  fingertips, body-relative wrist location + bimanual vector, velocity), each divided by a fixed
  train-only constant-pose baseline error and averaged with equal weight.
* ``P_txt``: frozen mBART caption features vs length-aware pooled motion features (body/left/right
  x [mean + 4 temporal bins]); 256-D projection heads trained with symmetric, language-aware,
  multi-positive InfoNCE on train pairs.  Valid only when dev retrieval beats both the random
  and a length-only control.

Proxies never use dev data for fitting, never enter SSL training, and a failed fit is reported
as unavailable rather than forced.
"""

import hashlib
import math
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data import collate
from ..pose import PARTS
from ..v2_controlled_native25.optimize import frame_intervals
from ..v2_controlled_native25.probe import fit_ridge

GEO_COMPONENTS = ("geo", "hand", "location", "velocity")
REPORTED_COMPONENTS = ("rot6", "geo", "fk", "hand", "location", "velocity")
TEMPORAL_BINS = 4


def tensor_sha(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fp32_view(trainer):
    """Trainer facade with autocast disabled, so proxy features are FP32 like measurement."""
    return SimpleNamespace(normalized=trainer.normalized, autocast=nullcontext,
                           device=trainer.device)


def decode_ridge(h, coefficient):
    """``[B,K,40,D]`` features -> normalized rot6 ``[B,K*patch,40,6]`` (differentiable in h)."""
    h1 = torch.cat((h, torch.ones_like(h[..., :1])), -1)
    out = torch.einsum("bkjd,jpdf->bkjpf", h1, coefficient)
    return out.transpose(2, 3).flatten(1, 2)


def geometry_components(trainer, pred, x, cpu, batch):
    _, parts = trainer.geometry.loss(pred, x, batch.available, batch.confidence,
                                     trainer.pose_stats, trainer.hp["fps"], trainer.hp["loss"],
                                     chunk=trainer.hp.get("geometry_chunk", 1024),
                                     frame_dt=frame_intervals(cpu, batch.x.device))
    return parts


class GeoProbe:
    def __init__(self, coefficient, scales, *, valid=True, reason=None, dev=None):
        self.coefficient = coefficient
        self.scales = scales
        self.valid = valid
        self.reason = reason
        self.dev = dev
        self.sha256 = tensor_sha(coefficient)

    def loss(self, trainer, h, x, cpu, batch):
        """Equal-weight standardized physical error; returns (scalar, component dict)."""
        pred = decode_ridge(h.float(), self.coefficient.to(h.device))
        parts = geometry_components(trainer, pred, x, cpu, batch)
        total = sum(parts[k] / self.scales[k] for k in GEO_COMPONENTS) / len(GEO_COMPONENTS)
        return total, {k: float(parts[k]) for k in REPORTED_COMPONENTS}


@torch.no_grad()
def constant_scales(trainer, source, clips):
    """Fixed train-only normalizers: errors of the train-mean pose (normalized zeros)."""
    totals = {k: 0. for k in REPORTED_COMPONENTS}
    n = 0
    for cpu in source.sequential(clips):
        batch = cpu.to(trainer.device)
        x = trainer.normalized(batch)
        parts = geometry_components(trainer, torch.zeros_like(x), x, cpu, batch)
        for k in totals:
            totals[k] += float(parts[k]) * len(cpu.items)
        n += len(cpu.items)
    scales = {k: v / n for k, v in totals.items()}
    if not all(math.isfinite(v) and v > 0 for v in scales.values()):
        raise ValueError(f"Degenerate constant-pose proxy scales {scales}")
    return scales


def fit_geo(trainer, encoder, source, train, dev, scales, *, ridge):
    """Fit the frozen readout on train clean features; validate it against the constant pose."""
    encoder.eval()
    coefficient = fit_ridge(fp32_view(trainer), encoder, source, train, ridge)
    probe = GeoProbe(coefficient, scales)
    total, n = 0., 0
    with torch.no_grad():
        for cpu in source.sequential(dev):
            batch = cpu.to(trainer.device)
            x = trainer.normalized(batch)
            h = encoder(x, batch.available, batch.available, batch.valid)
            value, _ = probe.loss(trainer, h, x, cpu, batch)
            total += float(value) * len(cpu.items)
            n += len(cpu.items)
    dev_value = total / n
    probe.dev = dev_value
    # 1.0 is the constant train-mean pose by construction of the scales.
    if not math.isfinite(dev_value) or dev_value >= 1.0:
        probe.valid, probe.reason = False, f"dev proxy {dev_value:.4f} not below constant pose 1.0"
    return probe


def pool_motion(h, valid_patches, bins=TEMPORAL_BINS):
    """Length-aware pooling: per part mean over joints, then mean + ``bins`` temporal means."""
    parts = []
    for part in PARTS:
        joint_valid = valid_patches[:, :, part].float()
        w = joint_valid / joint_valid.sum(-1, keepdim=True).clamp_min(1)
        parts.append((h[:, :, part] * w[..., None]).sum(2))
    x = torch.stack(parts, 2)  # [B, K, 3, D]
    frame = valid_patches.any(-1)  # [B, K]
    count = frame.sum(1).clamp_min(1)
    pooled = [(x * frame[..., None, None]).sum(1) / count[:, None, None]]
    position = torch.cumsum(frame.long(), 1) - 1
    bin_id = torch.where(frame, (position * bins) // count[:, None], -1)
    for b in range(bins):
        m = (bin_id == b)
        # Clips shorter than ``bins`` valid patches reuse the global mean for empty bins.
        mass = m.sum(1)
        value = (x * m[..., None, None]).sum(1) / mass.clamp_min(1)[:, None, None]
        pooled.append(torch.where((mass > 0)[:, None, None], value, pooled[0]))
    return torch.stack(pooled, 2).flatten(1)  # [B, 3 * (1 + bins) * D]


def text_pool(tokens, mask):
    w = mask.float() / mask.float().sum(1, keepdim=True).clamp_min(1)
    return (tokens.float() * w[..., None]).sum(1)


def normalize_caption(text):
    return " ".join(text.lower().split())


class TextHeads(nn.Module):
    def __init__(self, motion_dim, text_dim, width=256, temperature=.07):
        super().__init__()
        self.motion = nn.Sequential(nn.LayerNorm(motion_dim), nn.Linear(motion_dim, width))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.temperature = temperature

    def embed_motion(self, pooled):
        return F.normalize(self.motion(pooled), dim=-1)

    def embed_text(self, pooled):
        return F.normalize(self.text(pooled), dim=-1)


def multi_positive_nce(logits, positive, allowed):
    """``-log sum_pos softmax`` over allowed candidates, averaged over rows."""
    logits = logits.masked_fill(~allowed, float("-inf"))
    pos = logits.masked_fill(~(positive & allowed), float("-inf"))
    return (torch.logsumexp(logits, 1) - torch.logsumexp(pos, 1)).mean()


def contrastive_loss(heads, motion, text, languages, groups):
    m, t = heads.embed_motion(motion), heads.embed_text(text)
    logits = m @ t.T / heads.temperature
    allowed = languages[:, None] == languages[None, :]
    positive = groups[:, None] == groups[None, :]
    return .5 * (multi_positive_nce(logits, positive, allowed)
                 + multi_positive_nce(logits.T, positive.T, allowed.T))


def train_heads(motion, text, languages, groups, *, steps, batch, lr, seed, device):
    """Fit projection heads only, on cached frozen train features."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    heads = TextHeads(motion.shape[1], text.shape[1]).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=1e-4)
    n = len(motion)
    for _ in range(steps):
        idx = torch.randperm(n, generator=gen)[:min(batch, n)]
        loss = contrastive_loss(heads, motion[idx].to(device), text[idx].to(device),
                                languages[idx].to(device), groups[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return heads.eval().requires_grad_(False)


def expected_random_recall(n_candidates, n_positive, k):
    if k >= n_candidates:
        return 1.
    return 1 - math.comb(n_candidates - n_positive, k) / math.comb(n_candidates, k)


@torch.no_grad()
def retrieval(heads, motion, text, languages, groups, lengths=None, *, ks=(1, 5, 10)):
    """Within-language motion->text retrieval; duplicated captions form one positive group."""
    m = heads.embed_motion(motion)
    t = heads.embed_text(text)
    sims = m @ t.T
    ranks, random, same_len = [], {k: [] for k in ks}, []
    for i in range(len(m)):
        allowed = languages == languages[i]
        positive = (groups == groups[i]) & allowed
        best = sims[i][positive].max()
        negatives = allowed & ~positive
        rank = int((sims[i][negatives] > best).sum()) + 1
        ranks.append(rank)
        for k in ks:
            random[k].append(expected_random_recall(int(allowed.sum()), int(positive.sum()), k))
        if lengths is not None:
            close = allowed & (lengths == lengths[i])
            neg_close = close & ~positive
            same_len.append(int((sims[i][neg_close] > best).sum()) + 1)
    ranks = np.asarray(ranks)
    out = {f"R@{k}": float(np.mean(ranks <= k)) for k in ks}
    out |= {f"random_R@{k}": float(np.mean(random[k])) for k in ks}
    out["median_rank"] = float(np.median(ranks))
    if same_len:
        out["same_length_bin_R@1"] = float(np.mean(np.asarray(same_len) <= 1))
    return out


def length_features(frames, bins=8):
    frames = torch.as_tensor(frames, dtype=torch.float32)
    edges = torch.linspace(math.log1p(40), math.log1p(400), bins + 1)[1:-1]
    b = torch.bucketize(torch.log1p(frames), edges)
    return torch.cat((torch.log1p(frames)[:, None], F.one_hot(b, bins).float()), 1), b


class TextProbe:
    """Frozen heads plus the fixed dev caption bank used for the diagnostic gradient."""

    def __init__(self, heads, bank, bank_lang, bank_group, key_group, key_lang, *, valid,
                 reason, report):
        self.heads = heads
        self.bank = bank            # projected, normalized dev caption embeddings [N, 256]
        self.bank_lang = bank_lang
        self.bank_group = bank_group
        self.key_group = key_group  # clip key -> caption group id
        self.key_lang = key_lang    # clip key -> language id of the text encoder
        self.valid = valid
        self.reason = reason
        self.report = report
        self.sha256 = tensor_sha(*[p for p in heads.parameters()], bank)

    def loss(self, h, valid_patches, items):
        """Motion->bank multi-positive NCE for the given clean batch (differentiable in h)."""
        m = self.heads.embed_motion(pool_motion(h.float(), valid_patches))
        bank = self.bank.to(m.device)
        logits = m @ bank.T / self.heads.temperature
        groups = torch.tensor([self.key_group[i["v2_key"]] for i in items], device=m.device)
        languages = torch.tensor([self.key_lang[i["v2_key"]] for i in items], device=m.device)
        allowed = languages[:, None] == self.bank_lang.to(m.device)[None, :]
        positive = groups[:, None] == self.bank_group.to(m.device)[None, :]
        return multi_positive_nce(logits, positive, allowed)


@torch.no_grad()
def motion_bank(trainer, encoder, source, clips):
    rows, frames = [], []
    for cpu in source.sequential(clips):
        batch = cpu.to(trainer.device)
        x = trainer.normalized(batch)
        h = encoder(x, batch.available, batch.available, batch.valid).float()
        valid = batch.available.unflatten(1, (-1, encoder.patch)).any(2)
        rows.append(pool_motion(h, valid).cpu())
        frames.extend(int(n) for n in cpu.lengths)
    return torch.cat(rows), frames


@torch.no_grad()
def caption_bank(trainer, clips):
    items = [c.item | {"v2_key": c.key} for c in clips]
    rows, langs = [], []
    for i in range(0, len(items), 64):
        tokens, mask, lang = trainer.text_for(items[i:i + 64])
        rows.append(text_pool(tokens, mask).cpu())
        langs.append(lang.cpu())
    return torch.cat(rows), torch.cat(langs)


def caption_groups(clips_by_split):
    table = {}
    keys = {}
    for clips in clips_by_split:
        for c in clips:
            # One sign language per SOKE corpus; identical captions are one positive group.
            g = table.setdefault((c.item["src"], normalize_caption(c.item["text"])), len(table))
            keys[c.key] = g
    return keys


def fit_text(trainer, encoder, source, train, dev, *, steps, batch, lr, seed):
    """Fit heads on train, gate on dev retrieval vs random/length-only/permuted captions."""
    encoder.eval()
    key_group = caption_groups([train, dev])
    m_train, f_train = motion_bank(trainer, encoder, source, train)
    m_dev, f_dev = motion_bank(trainer, encoder, source, dev)
    t_train, l_train = caption_bank(trainer, train)
    t_dev, l_dev = caption_bank(trainer, dev)
    g_train = torch.tensor([key_group[c.key] for c in train])
    g_dev = torch.tensor([key_group[c.key] for c in dev])
    device = trainer.device
    heads = train_heads(m_train, t_train, l_train, g_train, steps=steps, batch=batch, lr=lr,
                        seed=seed, device=device)
    len_train, _ = length_features(f_train)
    len_dev, bins_dev = length_features(f_dev)
    length_heads = train_heads(len_train, t_train, l_train, g_train, steps=steps, batch=batch,
                               lr=lr, seed=seed, device=device)
    dev_args = (l_dev.to(device), g_dev.to(device))
    report = {"model": retrieval(heads, m_dev.to(device), t_dev.to(device), *dev_args,
                                 lengths=bins_dev.to(device)),
              "length_only": retrieval(length_heads, len_dev.to(device), t_dev.to(device),
                                       *dev_args)}
    # Caption permutation control: deranged captions within language should fall to chance.
    perm = torch.arange(len(dev))
    for lang in l_dev.unique():
        idx = torch.nonzero(l_dev == lang).flatten()
        if len(idx) > 1:
            perm[idx] = idx.roll(1)
    report["permuted_captions"] = retrieval(heads, m_dev.to(device), t_dev[perm].to(device),
                                            l_dev.to(device), g_dev[perm].to(device))
    model, length = report["model"], report["length_only"]
    valid = (model["R@5"] > length["R@5"] and model["R@5"] > model["random_R@5"]
             and model["median_rank"] < length["median_rank"])
    reason = None if valid else "dev retrieval does not beat random and length-only controls"
    report |= {"train_pairs": len(train), "dev_pairs": len(dev), "steps": steps,
               "duplicate_caption_groups_dev": int(len(g_dev) - len(g_dev.unique()))}
    bank = heads.embed_text(t_dev.to(device)).cpu()
    key_lang = {c.key: int(lang) for clips, langs in ((train, l_train), (dev, l_dev))
                for c, lang in zip(clips, langs.tolist(), strict=True)}
    return TextProbe(heads, bank, l_dev, g_dev, key_group, key_lang, valid=valid, reason=reason,
                     report=report)


def clean_batch(source, clips, patch):
    """Full native clips (no crop) for the proxy gradients on B'."""
    return collate([source.sample(c, "proxy") for c in clips], patch)
