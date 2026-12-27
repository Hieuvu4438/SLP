"""Losses of the renderer, along optimal warping paths, one path each for the body and the two hands, and of the transport.

The tracker finds no hand in many frames (18 % of the left-hand frames on PHOENIX, 31 % on CSL-Daily); the references
then hold one constant hand pose and a resting arm. Averaging "resting" and "signing" gives a hand that hangs half way
up, so both states have their own pose, and a probability says which one is shown, as voiced / unvoiced in speech.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .layers import take, velocity
from .renderer import ARM, LEFT, POSE, RIGHT, resting
from .warping import distances, paths

JOINT = ((1, 3, 5), (2, 4, 6))  # shoulder, elbow, wrist among the 12 body joints of the metric


def owner(size: int, groups, device) -> Tensor:
    s = torch.full((size,), -1, device=device)
    for k, g in enumerate(groups):
        s[torch.tensor(g, device=device)] = k
    return s


def render_losses(joints, y: Tensor, batch: dict, flat: Tensor, shape: Tensor | None = None) -> dict[str, Tensor]:
    """y [B,T,135 or 159]; batch x, body, hands, ok, mask -> pose, joint, velocity, state terms

    Each pose is trained only by reference frames of its own state. The probability is trained by the expected cost of
    the choice along the path, plus a cross-entropy. `shape` [B,T,2,K]: scores of the hand shapes, trained by the class of
    the reference hand (batch shape [B,T,2]) on the other end of the path.
    """
    a, r, logit = y[..., :POSE].float(), resting(y, flat).float(), y[..., POSE : POSE + 2].float()
    q, ok, mask = logit.sigmoid(), batch["ok"].float(), batch["mask"]
    (ba, ha), (br, hr) = joints(a), joints(r)
    total, n = mask.float().sum(1), mask.sum(1).tolist()
    with torch.no_grad():
        c = distances(ba, batch["body"])
        cr = distances(br, batch["body"])
        for s in (0, 1):
            for k in JOINT[s]:
                c[k] = (1 - q[:, :, None, s]) * c[k] + q[:, :, None, s] * cr[k]
        P = [paths(c.mean(0), n, n)]
        for s in (0, 1):
            c1, c0 = (distances(h[:, :, s], batch["hands"][:, :, s]).mean(0) for h in (ha, hr))
            P.append(paths((1 - q[:, :, None, s]) * c1 + q[:, :, None, s] * c0, n, n))
    both = ok * F.pad(ok[:, 1:], (0, 0, 0, 1))
    none = (1 - ok) * F.pad(1 - ok[:, 1:], (0, 0, 0, 1))
    js, ps = owner(12, JOINT, y.device), owner(POSE, ARM, y.device)

    def by(v, side, other):
        """per-side value [B,P,2] spread over joints or channels; `other` for those that belong to no arm"""
        return torch.where(side >= 0, v[..., side.clamp_min(0)], other)

    # body: one path
    i, j, w = P[0]
    w = w / total[:, None] / len(y)  # clips count the same; a longer path costs more, as in the metric
    wv = w * (j < (total[:, None] - 1))
    o, g = by(take(ok, j), js, 1.0), by(take(q, i), js, 0.0)
    ref = take(batch["body"], j)
    da, dr = (take(ba, i) - ref).norm(dim=-1), (take(br, i) - ref).norm(dim=-1)
    joint = 10 * ((o * da + (1 - o) * dr).mean(-1) * w).sum()
    choice = 10 * (((1 - g) * da.detach() + g * dr.detach()).mean(-1) * w).sum()
    op, xg = by(take(ok, j), ps, 1.0), take(batch["x"], j)
    e = op * F.smooth_l1_loss(take(a, i), xg, beta=0.5, reduction="none") + (1 - op) * F.smooth_l1_loss(take(r, i), xg, beta=0.5, reduction="none")
    pose = ((e[..., :30].mean(-1) + 0.3 * e[..., 120:].mean(-1)) * w).sum()
    vg = take(velocity(batch["body"]), j)
    va, vr = (take(velocity(ba), i) - vg).norm(dim=-1), (take(velocity(br), i) - vg).norm(dim=-1)
    speed = 10 * ((by(take(both, j), js, 1.0) * va + by(take(none, j), js, 0.0) * vr).mean(-1) * wv).sum()
    state = form = 0
    # hands: one path each
    for s, u in enumerate((LEFT, RIGHT)):
        i, j, w = P[s + 1]
        w = w / total[:, None] / len(y)
        wv = w * (j < (total[:, None] - 1))
        o, p = take(ok[..., s], j), take(q[..., s], i)
        pose = pose + 0.5 * (F.smooth_l1_loss(take(a[..., u], i), take(batch["x"][..., u], j), beta=0.5, reduction="none").mean(-1) * o * w).sum()
        ref = take(batch["hands"][:, :, s], j)
        d1, d0 = (take(ha[:, :, s], i) - ref).norm(dim=-1).mean(-1), (take(hr[:, :, s], i) - ref).norm(dim=-1).mean(-1)
        joint = joint + 5 * ((o * d1 + (1 - o) * d0) * w).sum()
        choice = choice + 5 * (((1 - p) * d1.detach() + p * d0.detach()) * w).sum()
        dv = take(velocity(ha[:, :, s]), i) - take(velocity(batch["hands"][:, :, s]), j)
        speed = speed + 5 * (dv.norm(dim=-1).mean(-1) * take(both[..., s], j) * wv).sum()
        if shape is not None:
            form = form + 0.5 * (F.cross_entropy(take(shape[:, :, s], i).float().transpose(1, 2), take(batch["shape"][..., s], j), reduction="none") * o * w).sum()
        state = state + 0.5 * (F.binary_cross_entropy_with_logits(take(logit[..., s], i), 1 - o, reduction="none") * w).sum()
    return dict(pose=pose, joint=joint, choice=choice, speed=speed, state=state) | (dict(shape=form) if shape is not None else {})


def transport_losses(joints, x1: Tensor, y: dict, mask: Tensor, sigma: Tensor) -> dict[str, Tensor]:
    """squared errors of pose, joints and joint velocities: their minimum is the mean, which a flow needs to end in the right
    distribution"""
    w, ok, m = mask.float() / mask.sum(), y["ok"].float(), mask.float()
    e = ((x1 - y["x"]) / sigma) ** 2
    hand = e[..., 30:120].unflatten(-1, (2, 45)).mean(-1)
    pose = ((e[..., :30].mean(-1) + 0.3 * e[..., 120:].mean(-1) + (hand * ok).mean(-1)) * w).sum()
    db, dh = (a - b for a, b in zip(joints(x1), (y["body"], y["hands"])))
    joint = 100 * ((db.pow(2).sum(-1).mean(-1) + (dh.pow(2).sum(-1).mean(-1) * ok).mean(-1)) * w).sum()
    vb, vh = db[:, 1:] - db[:, :-1], dh[:, 1:] - dh[:, :-1]
    speed = 2500 * ((vb.pow(2).sum(-1).mean(-1) + (vh.pow(2).sum(-1).mean(-1) * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w[:, 1:] * m[:, :-1]).sum()
    return dict(pose=pose, joint=joint, speed=speed)
