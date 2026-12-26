"""Frame by frame loss for clips whose signs stand where the reference has them.

V23 compares along warping paths, because it does not know when a sign is made; a path can walk past a short movement, and
of the movement itself only its mean speed is compared. On the reference's own time line pose and velocity of every frame
can be asked for. Parts, units and weights are those of V23's coupled cost.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .objectives import _fast_dtw_path, _pairwise_l2

FINGERTIPS = (4, 8, 12, 16, 20)


def _parts(st: dict[str, Tensor]) -> dict[str, tuple[Tensor, float, float]]:
    """part -> points [B,S,J,D], unit of the distance, weight"""
    return dict(
        body=(st["body"], 0.10, 0.36),
        landmarks=(st["landmarks"], 0.10, 0.30),
        palm=(st["palm_rot"].flatten(-2), 0.50, 0.22),
        lhand=(st["lhand"], 0.03, 0.07),
        rhand=(st["rhand"], 0.03, 0.07),
        lfingers=(st["lhand_c"], 0.022, 0.07),
        rfingers=(st["rhand_c"], 0.022, 0.07),
        face=(st["face"][..., None, :] / st["face"].shape[-1] ** 0.5, 1.0, 0.06),
    )


def direct_loss(pred: dict[str, Tensor], ref: dict[str, Tensor], mask: Tensor, speed: float = 1.0) -> Tensor:
    """mean over the frames [B,S] of the distance of all parts + `speed` x the distance of their changes to the next frame"""
    m, total, norm = mask.float(), 0.0, 0.0
    p, r = _parts(pred), _parts(ref)
    for k, (a, unit, w) in p.items():
        a, b = a.float(), r[k][0].float()
        j = torch.ones(a.shape[2], device=a.device)
        if "hand" in k or "fingers" in k:
            j[list(FINGERTIPS)] = 1.5
        j = j / j.sum()

        def gap(x: Tensor, y: Tensor, v: Tensor) -> Tensor:
            d = (((x - y).square().sum(-1) + 1e-8).sqrt() * j).sum(-1)
            return ((d * v).sum(1) / v.sum(1).clamp_min(1)).mean() / unit

        total = total + w * (gap(a, b, m) + speed * gap(a[:, 1:] - a[:, :-1], b[:, 1:] - b[:, :-1], m[:, 1:] * m[:, :-1]))
        norm += w
    return total / norm


def protocol_loss(pred: dict[str, Tensor], ref: dict[str, Tensor], mask: Tensor, other: Tensor | None = None, contrast: float = 0.0, unit: float = 0.10) -> Tensor:
    """The error of the benchmark itself as a loss: DTW-JPE Body + DTW-JPE Hand (mean of both hands).

    Body = 12 upper-body joints from the pelvis, a hand = 21 joints from its wrist, each on its own best path. The path is
    found exactly and then held, which gives the exact gradient almost everywhere (Danskin). Summed along the paths as the
    benchmark does, so a long clip counts more; per frame of the batch, in units of 10 cm, so it does not depend on the corpus.
    The clip has the length of the reference: a shorter clip is no way to lower this loss.

    contrast (0 to 1) x the same error to the real clip of another sentence, `other` [B] = its place in the batch, is taken off:
    a motion that suits every sentence gains nothing by that. For squared distances the best answer is E[y] + (E[y | sentence] - E[y]) / (1 - contrast)."""
    n, total = mask.sum(1).long(), 0.0
    for part, w in (("body", 1.0), ("lhand", 0.5), ("rhand", 0.5)):
        x, y = pred[part].float(), ref[part].float()
        for sign, real, m in ((1.0, y, n), (-contrast, None if other is None else y[other], None if other is None else n[other])):
            if not sign:
                continue
            cost = _pairwise_l2(x, real)
            at = cost.detach().double().cpu().numpy()
            for b, (k, q) in enumerate(zip(n.tolist(), m.tolist())):
                i, j = (torch.from_numpy(v).to(cost.device) for v in _fast_dtw_path(np.ascontiguousarray(at[b, :k, :q])))
                total = total + sign * w * cost[b, i, j].sum()
    return total / n.sum() / unit


def another(texts: list[str], rng: np.random.Generator) -> list[int]:
    """for every clip the place of a random other one with another sentence (its own place if there is none)"""
    out = []
    for i, t in enumerate(texts):
        free = [k for k, u in enumerate(texts) if u != t]
        out.append(int(rng.choice(free)) if free else i)
    return out


def count_loss(expected: Tensor, tokens: Tensor) -> Tensor:
    """Poisson likelihood of the number of tokens (half the deviance, 0 = exact): its best answer is the mean number, so the
    clips as a whole come out as long as real ones, and a long clip may be off by more than a short one"""
    u, n = expected.float(), tokens.float()
    return (u - n + n * (n / u).log()).mean()
