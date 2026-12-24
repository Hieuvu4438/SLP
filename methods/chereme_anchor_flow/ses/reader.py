"""Pose-to-gloss CTC reader (TRAIN only) and forced alignment of the known gloss order."""

import collections

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

TIPS = (4, 6, 8, 10, 12, 14, 16, 18, 20)


def reader_features(st: dict[str, Tensor]) -> Tensor:
    """[B, T, 81]: wrists relative to neck, nose and each other, palm frames, finger joints."""
    b, t = st["landmarks"].shape[:2]
    lm = st["landmarks"].float()
    tips = torch.stack((st["lhand_c"].float(), st["rhand_c"].float()), 2)[:, :, :, list(TIPS)]
    return torch.cat(
        (
            lm[:, :, [2, 3, 6]].reshape(b, t, 9) / 0.12,
            lm[:, :, :2].reshape(b, t, 6) / 0.12,
            st["palm_rot"].float()[..., :2].reshape(b, t, 12) / 0.6,
            tips.reshape(b, t, 54) / 0.03,
        ),
        -1,
    )


class GlossReader(nn.Module):
    """TCN, total stride 4, receptive field 33 frames (about 1.3 s at 25 fps)."""

    def __init__(self, d: int, k: int, w: int = 384):
        super().__init__()
        self.inp = nn.Linear(2 * d, w)
        self.a = nn.ModuleList([nn.Conv1d(w, w, 3, padding=1) for _ in range(5)])
        self.n = nn.ModuleList([nn.BatchNorm1d(w) for _ in range(5)])
        self.out = nn.Linear(w, k)

    def forward(self, x: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        dx = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
        h = F.dropout(self.inp(torch.cat((x, 3 * dx), -1)), 0.1, self.training).transpose(1, 2)
        m = valid[:, None].float()
        for i, (c, n) in enumerate(zip(self.a, self.n)):
            h = (h + F.gelu(n(c(h * m)))) * m
            h = F.dropout(h, 0.25, self.training)
            if i in (1, 3):
                h = F.avg_pool1d(h, 2, ceil_mode=True)
                m = F.max_pool1d(m, 2, ceil_mode=True)
        return self.out(h.transpose(1, 2)).float().log_softmax(-1), m[:, 0].sum(1).long()


def ctc_windows(lp: np.ndarray, ids: list[int], frames: int) -> list[tuple[int, int]] | None:
    """Viterbi alignment of `ids` to log-probabilities [T/4, K]; windows split at peak midpoints."""
    lab = [0]
    for i in ids:
        lab += [i, 0]
    n = len(lab)
    s, bp = np.full((len(lp), n), -np.inf), np.zeros((len(lp), n), int)
    s[0, 0] = lp[0, 0]
    if n > 1:
        s[0, 1] = lp[0, lab[1]]
    for u in range(1, len(lp)):
        for j in range(n):
            c = [j, j - 1] + ([j - 2] if j % 2 and j > 1 and lab[j] != lab[j - 2] else [])
            k = max((k for k in c if k >= 0), key=lambda k: s[u - 1, k])
            s[u, j], bp[u, j] = s[u - 1, k] + lp[u, lab[j]], k
    j = n - 1 if s[-1, n - 1] > s[-1, n - 2] else n - 2
    if not np.isfinite(s[-1, j]):
        return None
    pos = collections.defaultdict(list)
    for u in range(len(lp) - 1, -1, -1):
        if j % 2:
            pos[j // 2].append(u)
        j = bp[u, j]
    c = np.array([np.mean(pos[k]) for k in range(len(ids))]) * 4 + 2
    e = np.r_[max(0, c[0] - 8), (c[1:] + c[:-1]) / 2, min(frames, c[-1] + 8)]
    return [(int(a), max(int(a) + 1, int(b))) for a, b in zip(e[:-1], e[1:])]
