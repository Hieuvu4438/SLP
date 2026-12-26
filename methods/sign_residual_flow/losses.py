"""Frame by frame loss for clips whose signs stand where the reference has them.

V23 compares along warping paths, because it does not know when a sign is made; a path can walk past a short movement, and
of the movement itself only its mean speed is compared. On the reference's own time line pose and velocity of every frame
can be asked for. Parts, units and weights are those of V23's coupled cost.
"""

from __future__ import annotations

import torch
from torch import Tensor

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
