"""Training clips as flat tensors on the device; batches are cut and time-stretched there without Python loops."""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from torch import Tensor

from .renderer import ARM

START, END = "<s>", "</s>"
FINGERS = (slice(30, 75), slice(75, 120))  # left, right


def steady(x: np.ndarray, seen: np.ndarray, cut: float) -> np.ndarray:
    """motion [T,133] without the shaking of the pose tracker: zero-phase low-pass at `cut` cycles per frame

    The fingers are first carried across the frames in which the hand was not found [T,2]; there they keep their pose.
    """
    if len(x) < 16 or not cut:
        return x
    y, t = x.astype(np.float64), np.arange(len(x))
    for s, u in enumerate(FINGERS):
        k = np.flatnonzero(seen[:, s])
        if 0 < len(k) < len(x):
            y[:, u] = np.stack([np.interp(t, k, c) for c in y[k, u].T], 1)
    y = sosfiltfilt(butter(2, 2 * cut, output="sos"), y, axis=0, padlen=min(12, len(x) - 1)).astype(np.float32)
    for s, u in enumerate(FINGERS):
        y[~seen[:, s], u] = x[~seen[:, s], u]
    return y


class Clips:
    """x [N,133] normalised SOKE vectors, ok [N,2] hand found by the tracker, items = signs with their frames"""

    def __init__(self, targets, texts: list[str], joints, unnormalise, device: str):
        seqs = [np.asarray(t, np.float32) for t in targets]
        self.len = np.array([len(s) for s in seqs])
        self.off = np.r_[0, np.cumsum(self.len)]
        x = torch.from_numpy(np.concatenate(seqs))
        self.x = x.to(device)
        self.ok = torch.cat([unnormalise(self.x[s : s + 65536])[:, 30:120].reshape(-1, 2, 45).abs().amax(-1) >= 1e-5 for s in range(0, len(x), 65536)])
        self.texts, self.device, self.joints = texts, device, joints
        self.manner = torch.zeros(len(seqs), 0, device=device)  # how every clip is signed, see `manner_of`
        self.more: dict[str, Tensor] = {}  # further values per frame
        self.shape: Tensor | None = None  # class of the shape of both hands per frame [N,2]

    def steady(self, cut: float) -> Clips:
        """the same clips without the shaking of the pose tracker"""
        c, x, ok = copy.copy(self), self.x.cpu().numpy(), self.ok.cpu().numpy()
        c.x = torch.from_numpy(np.concatenate([steady(x[a:b], ok[a:b], cut) for a, b in zip(self.off[:-1], self.off[1:])])).to(self.device)
        return c

    def moved(self, ids, x: list[Tensor], ok: list[Tensor], **more: list[Tensor]) -> Clips:
        """the sentences `ids` with other motion and further values per frame; no signs are kept"""
        c, join = copy.copy(self), lambda v: torch.cat(v).to(self.device)
        c.texts, c.len, c.manner = [self.texts[i] for i in ids], np.array([len(v) for v in x]), self.manner[torch.as_tensor(np.asarray(ids), device=self.device)]
        c.off, c.x, c.ok, c.shape = np.r_[0, np.cumsum(c.len)], join(x), join(ok), None
        c.more = {k: join(v) for k, v in more.items()}
        c.set_items([[("", 0, int(k))] for k in c.len], vocab=self.vocab)
        return c

    def set_items(self, windows: list[list[tuple[str, int, int]]], clear: list[list[float]] | None = None, least: int = 1, vocab: list[str] | None = None) -> None:
        """signs with frames, and how clearly every one of them is signed (1 where nothing is told); the still parts before the
        first and after the last sign become items of their own; signs in fewer than `least` places have no entry in the vocabulary"""
        clear = clear or [[1.0] * len(w) for w in windows]
        items = [[(START, 0, max(1, w[0][1]))] + [(g, max(1, a), e) for g, a, e in w] + [(END, w[-1][2], int(k))] if w else [] for w, k in zip(windows, self.len)]
        self.items = items
        count = Counter(g for w in items for g, *_ in w)
        self.vocab = vocab or sorted(g for g, k in count.items() if k >= least)
        self.index = {g: k for k, g in enumerate(self.vocab)}
        self.keep = np.array([i for i, w in enumerate(items) if w])
        size = max(len(w) for w in items)
        g, a, z = np.full((len(items), size), len(self.vocab)), np.full((len(items), size), 1e7), np.zeros((len(items), size), np.float32)
        for i, w in enumerate(items):
            g[i, : len(w)], a[i, : len(w)] = [self.index.get(q[0], len(self.vocab)) for q in w], [q[1] for q in w]
            z[i, : len(w)] = [1.0, *clear[i], 1.0] if w else []
        self.count = np.array([len(w) for w in items])
        self.g, self.a, self.clear = (torch.as_tensor(v, device=self.device) for v in (g, a, z))

    def batch(self, ids: np.ndarray, rng: np.random.Generator, stretch: float = 0.15) -> dict[str, Tensor]:
        dev, t = self.device, lambda v: torch.as_tensor(v, device=self.device)
        full = self.len[ids]
        m = np.clip(np.round(full * np.exp(rng.uniform(-stretch, stretch, len(ids)))), 32, 480).astype(int)
        size, k = (int(m.max()) + 3) // 4 * 4, int(self.count[ids].max())
        n, old, cnt, i = t(m), t(full.astype(np.float64)), t(self.count[ids]), t(ids)
        item = torch.arange(k, device=dev)[None] < cnt[:, None]
        a = (self.a[i, :k] * (n / old)[:, None]).round()
        e = torch.cat((a[:, 1:], a[:, -1:]), 1).scatter(1, cnt[:, None] - 1, n[:, None].double())
        e = torch.maximum(e, a + 1)
        fr = torch.arange(size, device=dev)[None].expand(len(ids), -1)
        mask = fr < n[:, None]
        own = torch.searchsorted(a.contiguous(), fr.double().contiguous(), right=True) - 1
        own = torch.minimum(own.clamp_min(0), cnt[:, None] - 1) * mask
        p = fr * ((old - 1) / (n - 1).clamp_min(1))[:, None]
        lo = torch.minimum(p.floor(), (old[:, None] - 2).clamp_min(0))
        w, base = ((p - lo) * mask).float()[..., None], t(self.off[ids])[:, None]
        src = (base + lo.long()) * mask
        x, *more = ((1 - w) * v[src] + w * v[(src + 1).clamp_max(len(v) - 1)] for v in (self.x, *self.more.values()))
        with torch.no_grad():
            body, hands = self.joints(x)
        return dict(g=self.g[i, :k], clear=self.clear[i, :k], item=item, a=(a * item).long(), e=(e * item).long(), own=own, mask=mask,
                    frames=n, manner=self.manner[i], x=x, body=body, hands=hands, ok=self.ok[src], **dict(zip(self.more, more)),
                    **({} if self.shape is None else dict(shape=self.shape[src])))


@torch.no_grad()
def manner_of(clips: Clips, parts: int = 8) -> tuple[Tensor, float]:
    """how every training clip is signed, whatever it says [clips, parts + 2], mean 0 and variance 1, and the share of the mean
    postures that `parts` numbers keep

    The numbers: principal components of the mean pose of trunk and arms, an arm only while its hand is seen, without the first and
    the last tenth of the clip; then log amplitude and log speed of the arms.
    """
    dev, x, arms = clips.x.device, clips.x[:, :30], [*ARM[0], *ARM[1]]
    n, start = torch.as_tensor(clips.len, device=dev), torch.as_tensor(clips.off[:-1], device=dev)
    own = torch.repeat_interleave(torch.arange(len(n), device=dev), n)  # the clip of every frame
    t, edge = torch.arange(len(own), device=dev) - start[own], torch.where(n > 6, (n // 10).clamp_min(1), 0)
    w = ((t >= edge[own]) & (t < (n - edge)[own])).float()[:, None].repeat(1, 30)
    for side, ch in enumerate(ARM):
        w[:, ch] *= clips.ok[:, side, None]

    def total(v: Tensor, clip: Tensor = own) -> Tensor:
        return torch.zeros(len(n), v.shape[1], device=dev).index_add_(0, clip, v)

    frames = total(w)
    posture = total(x * w) / frames.clamp_min(1)
    far = (total((x - posture[own]) ** 2 * w) / frames.clamp_min(1))[:, arms].sum(1) / (frames[:, arms] >= 5).sum(1).clamp_min(1)
    v = (w[1:] * w[:-1] * (own[1:] == own[:-1])[:, None])[:, arms]
    fast = total((x[1:] - x[:-1])[:, arms].abs() * v, own[1:]).sum(1) / total(v, own[1:]).sum(1).clamp_min(1)
    posture = torch.where(frames >= 5, posture, torch.nan)
    posture = torch.where(posture.isnan(), posture.nanmean(0), posture)
    u, s, _ = torch.linalg.svd(posture - posture.mean(0), full_matrices=False)
    out = torch.cat((u[:, :parts], torch.stack((far.sqrt(), fast), 1).clamp_min(1e-3).log()), 1)
    return (out - out.mean(0)) / out.std(0).clamp_min(1e-6), float((s[:parts] ** 2).sum() / (s**2).sum())


def buckets(clips: Clips, size: int, rng: np.random.Generator, ids: np.ndarray | None = None):
    """endless batches of clips of similar length, from all clips or from `ids`"""
    while True:
        o = rng.permutation(clips.keep if ids is None else ids)
        o = o[np.argsort(clips.len[o] + rng.uniform(-12, 12, len(o)))]
        parts = [o[s : s + size] for s in range(0, max(1, len(o) - size + 1), size)]
        yield from (parts[k] for k in rng.permutation(len(parts)))
