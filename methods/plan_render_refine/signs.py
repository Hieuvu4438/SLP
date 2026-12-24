"""Where every sign of a training clip lies: a pose-to-gloss CTC reader and the forced alignment of the known order.

Trained on real TRAIN motion only and used only to cut training clips into signs; it never scores or steers a generator.
"""

from __future__ import annotations

import numpy as np
import torch
from numba import njit
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

TIPS = [4, 6, 8, 10, 12, 14, 16, 18, 20]


def reader_features(body: Tensor, hands: Tensor) -> Tensor:
    """body [N,12,3], hands [N,2,21,3] from the wrists -> [N,81]: place, palm direction and finger shape of both hands"""
    n = len(body)
    wrist, neck, nose = body[:, [5, 6]], body[:, :1], body[:, 11:12]
    u = F.normalize(hands[:, :, 9], dim=-1)  # wrist -> base of the middle finger
    w = F.normalize(torch.linalg.cross(u, hands[:, :, 5] - hands[:, :, 17], dim=-1), dim=-1)
    frame = torch.stack((u, torch.linalg.cross(w, u, dim=-1), w), -1)  # columns
    local = hands[:, :, TIPS] @ frame
    place = torch.cat((wrist - neck, wrist - nose, wrist[:, :1] - wrist[:, 1:]), 1)
    return torch.cat((place.reshape(n, 15) / 0.12, frame[..., :2].reshape(n, 12) / 0.6, local.reshape(n, 54) / 0.03), 1)


class SignReader(nn.Module):
    """temporal convolutions, stride 4, 33 frames (1.3 s) of context, so that it reads signs and not sentences"""

    def __init__(self, signs: int, d: int = 81, width: int = 384):
        super().__init__()
        self.inp = nn.Linear(2 * d, width)
        self.a = nn.ModuleList([nn.Conv1d(width, width, 3, padding=1) for _ in range(5)])
        self.n = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(5)])
        self.out = nn.Linear(width, signs + 1)  # 0 = blank

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        dx = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
        h = F.dropout(self.inp(torch.cat((x, 3 * dx), -1)), 0.1, self.training).transpose(1, 2)
        m = mask[:, None].float()
        for i, (c, n) in enumerate(zip(self.a, self.n)):
            h = F.dropout((h + F.gelu(n(c(h * m)))) * m, 0.25, self.training)
            if i in (1, 3):
                h, m = F.avg_pool1d(h, 2, ceil_mode=True), F.max_pool1d(m, 2, ceil_mode=True)
        return self.out(h.transpose(1, 2)).float().log_softmax(-1), m[:, 0].sum(1).long()


def stretch(x: Tensor, n: Tensor, m: Tensor) -> Tensor:
    """clips [B,T,D] of n frames resampled to m frames (linear, ends on ends); the last frame is repeated behind the end"""
    pos = torch.arange(int(m.max()), device=x.device)[None] * ((n - 1) / (m - 1).clamp_min(1))[:, None]
    pos = torch.minimum(pos, (n - 1)[:, None])
    a = pos.long()
    b, f = torch.minimum(a + 1, (n - 1)[:, None]), (pos - a)[..., None].to(x.dtype)
    size = (-1, -1, x.shape[-1])
    return x.gather(1, a[..., None].expand(size)) * (1 - f) + x.gather(1, b[..., None].expand(size)) * f


def collate(clips: list[Tensor], rng=None) -> tuple[Tensor, Tensor]:
    """padded batch and frame mask; with rng: random speed, smoothness and noise"""
    x, dev = pad_sequence([c.float() for c in clips], True), clips[0].device
    n = torch.tensor([len(c) for c in clips], device=dev)
    if rng is None:
        return x, torch.arange(x.shape[1], device=dev)[None] < n[:, None]
    m = np.maximum(16, np.round([len(c) * rng.uniform(0.8, 1.25) for c in clips])).astype(np.int64)
    m = torch.from_numpy(m).to(dev)
    x = stretch(x, n, m)
    y = F.avg_pool1d(F.pad(x.transpose(1, 2), (2, 2), mode="replicate"), 5, 1).transpose(1, 2)
    x = torch.where(torch.from_numpy(rng.random(len(clips)) < 0.4).to(dev)[:, None, None], y, x)
    mask = torch.arange(x.shape[1], device=dev)[None] < m[:, None]
    return (x + 0.08 * torch.randn_like(x)) * mask[..., None], mask


def train_reader(clips: list[Tensor], labels: list[list[int]], signs: int, epochs: int = 40, batch: int = 32,
                 seed: int = 0, log=print) -> SignReader:
    """clips [T,81] feature tensors on the training device; labels are 1-based sign indices"""
    rng, dev = np.random.default_rng(seed), clips[0].device
    use = [i for i, y in enumerate(labels) if y and len(clips[i]) // 4 > len(y)]
    net = SignReader(signs).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    steps = max(1, len(use) // batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps, pct_start=0.15)
    size = np.array([len(clips[i]) for i in use])
    for ep in range(epochs):
        o, total = np.argsort(size + rng.uniform(-15, 15, len(size))), 0.0
        parts = [o[s * batch : (s + 1) * batch] for s in range(steps)]
        for k in rng.permutation(len(parts)):
            ids = [use[q] for q in parts[k]]
            lp, n = net(*collate([clips[i] for i in ids], rng))
            y = [torch.tensor(labels[i]) for i in ids]
            loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(y).to(dev), n.cpu(), torch.tensor([len(q) for q in y]), zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            total += float(loss.detach())
        if ep % 5 == 4 or ep == epochs - 1:
            log(f"sign reader epoch {ep + 1}: ctc {total / steps:.3f}")
    return net.eval()


@njit(cache=True)
def _viterbi(lp, lab):
    n, k = len(lp), len(lab)
    s, back = np.full((n, k), -np.inf), np.zeros((n, k), np.int64)
    s[0, 0] = lp[0, lab[0]]
    if k > 1:
        s[0, 1] = lp[0, lab[1]]
    for u in range(1, n):
        for j in range(k):
            best, b = s[u - 1, j], j
            if j > 0 and s[u - 1, j - 1] > best:
                best, b = s[u - 1, j - 1], j - 1
            if j % 2 == 1 and j > 1 and lab[j] != lab[j - 2] and s[u - 1, j - 2] > best:
                best, b = s[u - 1, j - 2], j - 2
            s[u, j], back[u, j] = best + lp[u, lab[j]], b
    j = k - 1 if k < 2 or s[-1, k - 1] > s[-1, k - 2] else k - 2
    out = np.full(n, -1)
    if np.isfinite(s[-1, j]):
        for u in range(n - 1, -1, -1):
            out[u] = j
            j = back[u, j]
    return out


def sign_windows(lp: np.ndarray, ids: list[int], frames: int) -> list[tuple[int, int]] | None:
    """most likely alignment of the known signs to log-probabilities [T/4, signs+1]; cut half way between the centres"""
    lab = np.zeros(2 * len(ids) + 1, np.int64)
    lab[1::2] = ids
    z = _viterbi(lp.astype(np.float64), lab)
    if z[0] < 0 or any(not (z == 2 * k + 1).any() for k in range(len(ids))):
        return None
    c = np.array([np.flatnonzero(z == 2 * k + 1).mean() for k in range(len(ids))]) * 4 + 2
    e = np.r_[max(0.0, c[0] - 8), (c[1:] + c[:-1]) / 2, min(float(frames), c[-1] + 8)]
    w = [(int(a), max(int(a) + 1, int(b))) for a, b in zip(e[:-1], e[1:])]
    return w


@torch.no_grad()
def align(net: SignReader, clips: list[Tensor], labels: list[list[int]], batch: int = 64) -> list[list[tuple[int, int, int]]]:
    """[(sign, first frame, end), ...] of every clip; empty where the alignment fails"""
    out, order = [[] for _ in clips], np.argsort([len(c) for c in clips])
    for s in range(0, len(order), batch):
        ids = order[s : s + batch]
        lp, n = net(*collate([clips[i] for i in ids]))
        for i, p, k in zip(ids, lp.cpu().numpy(), n.tolist()):
            w = sign_windows(p[:k], labels[i], len(clips[i])) if labels[i] else None
            out[i] = [(g, a, b) for g, (a, b) in zip(labels[i], w)] if w else []
    return out
