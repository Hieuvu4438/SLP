"""Frame by frame loss for clips whose signs stand where the reference has them.

V23 compares along warping paths, because it does not know when a sign is made; a path can walk past a short movement, and
of the movement itself only its mean speed is compared. On the reference's own time line pose and velocity of every frame
can be asked for. Parts, units and weights are those of V23's coupled cost.
"""

from __future__ import annotations

from collections.abc import Callable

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


def _along(pred: list[Tensor], ref: list[Tensor], weight: list[float], n: list[int], m: list[int]) -> Tensor:
    """weighted distances of the points [B,S,J,D] summed along the best common path of every clip, all clips together.
    The path is found exactly and then held, which gives the exact gradient almost everywhere (Danskin)"""
    cost = sum(w * _pairwise_l2(x.float(), y.float()) for x, y, w in zip(pred, ref, weight, strict=True))
    at, total = cost.detach().double().cpu().numpy(), 0.0
    for b, (k, q) in enumerate(zip(n, m, strict=True)):
        i, j = (torch.from_numpy(v).to(cost.device) for v in _fast_dtw_path(np.ascontiguousarray(at[b, :k, :q])))
        total = total + cost[b, i, j].sum()
    return total


def chain(st: dict[str, Tensor]) -> dict[str, list[Tensor]]:
    """the parts of a person, each seen from the part that carries it: arms from the pelvis, palms by their direction, fingers
    from the palm. points [B,S,J,D]"""
    return dict(arms=[st["body"]], palms=[st["palm_rot"].flatten(-2)], fingers=[st["lhand_c"], st["rhand_c"]])


def chance(state: list[Tensor], texts: list[str], unpack: Callable[[Tensor], dict[str, Tensor]], rng: np.random.Generator, pairs: int = 512) -> dict[str, float]:
    """how far the real clips of two different sentences are apart in every part, on the best path of the whole person.
    The path depends on the units of the parts and the units on the path: a few rounds settle both, so that with these units two
    different sentences are 1 apart in every part. state: packed 3D states of the clips [S,211]"""
    if len(set(texts)) < 2:
        raise ValueError("needs clips of two sentences")
    costs = []
    while len(costs) < pairs:
        a, b = rng.integers(len(state), size=2)
        if texts[a] != texts[b]:
            x, y = (chain(unpack(state[k][None].float())) for k in (a, b))
            costs.append({k: (sum(_pairwise_l2(u, v)[0] for u, v in zip(x[k], y[k], strict=True)) / len(x[k])).numpy() for k in x})
    units = {k: float(np.mean([q[k].mean() for q in costs])) for k in costs[0]}
    for _ in range(5):
        path = [_fast_dtw_path(np.ascontiguousarray(sum(q[k].astype(np.float64) / units[k] for k in units))) for q in costs]
        units = {k: float(np.concatenate([q[k][p] for q, p in zip(costs, path, strict=True)]).mean()) for k in units}
    return units


def _contrasted(groups, pred, ref, mask: Tensor, other: Tensor | None, contrast: float) -> Tensor:
    """groups of (points of a state, weights) with a path of their own; per frame of the batch.
    contrast (0 to 1) x the same error to the real clip of another sentence, `other` [B] = its place in the batch, is taken off:
    a motion that suits every sentence gains nothing by that. For squared distances the best answer is
    E[y] + (E[y | sentence] - E[y]) / (1 - contrast)."""
    n, total = mask.sum(1).long(), 0.0
    for points, weight in groups:
        x, y = points(pred), points(ref)
        total = total + _along(x, y, weight, n.tolist(), n.tolist())
        if other is not None and contrast:
            total = total - contrast * _along(x, [v[other] for v in y], weight, n.tolist(), n[other].tolist())
    return total / n.sum()


def protocol_loss(pred: dict[str, Tensor], ref: dict[str, Tensor], mask: Tensor, other: Tensor | None = None, contrast: float = 0.0, unit: float = 0.10, shape: bool = False) -> Tensor:
    """The error of the benchmark itself as a loss: DTW-JPE Body + DTW-JPE Hand (mean of both hands).

    Body = 12 upper-body joints from the pelvis, a hand = 21 joints from its wrist, each on its own best path. Summed along the
    paths as the benchmark does, so a long clip counts more; per frame of the batch, in units of 10 cm, so it does not depend on
    the corpus. The clip has the length of the reference: a shorter clip is no way to lower this loss. Bent fingers are: where the
    way the palm faces is unsure, a short reach is the best answer to it.
    shape = True: every hand is compared twice on its path, as it is seen and with both palms turned alike, so that bending the
    fingers costs as much as it saves."""
    see = lambda k: (lambda s: [s[k], s[k + "_c"]], [0.5 / unit] * 2) if shape else (lambda s: [s[k]], [0.5 / unit])  # noqa: E731
    groups = [(lambda s: [s["body"]], [1 / unit]), see("lhand"), see("rhand")]
    return _contrasted(groups, pred, ref, mask, other, contrast)


def chain_loss(pred: dict[str, Tensor], ref: dict[str, Tensor], mask: Tensor, units: dict[str, float], other: Tensor | None = None, contrast: float = 0.0) -> Tensor:
    """The error of the arms, of the way the palms face and of the shape of the fingers, on one path for the whole person.

    Every part is measured from the part that carries it, so an unsure palm is no reason to bend the fingers, and in units of the
    distance between real clips of two different sentences (see `chance`): 1 = no better than another sentence. No other weights."""
    names = [k for k, v in chain(ref).items() for _ in v]
    parts = {k: len(v) for k, v in chain(ref).items()}
    weight = [1 / (len(parts) * parts[k] * units[k]) for k in names]
    return _contrasted([(lambda s: [x for v in chain(s).values() for x in v], weight)], pred, ref, mask, other, contrast)


def size_loss(pred: dict[str, Tensor], ref: dict[str, Tensor], mask: Tensor, units: dict[str, float], least: float = 0.05, lags: tuple[int, ...] = ()) -> Tensor:
    """How large the movements of a clip are against the reference: the squared log ratio of the spreads around the mean place,
    mean over the arm, the palm and the fingers of both sides.
    lags (steps of the states): the same also for how far a part gets within so many steps, mean over all time scales. The spread of
    a clip is mostly raising and lowering the arms; the movements inside the signs are the short scales.

    Where the sentence leaves open how a sign is made, the answer with the lowest error is a small movement in between. This
    term holds the size of the movements over the whole clip and leaves it to the error where to spend it. Spreads below `least`
    of the distance between two sentences count as standing still."""
    m = mask.float()[..., None, None]

    def spread(x: Tensor, unit: float) -> Tensor:
        x = x.float()
        far = (x - (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)).square().sum(-1, keepdim=True)
        return ((far * m).sum((1, 2, 3)) / (m.sum((1, 2, 3)) * x.shape[2]).clamp_min(1) + (least * unit) ** 2).sqrt()

    def reach(x: Tensor, unit: float, k: int) -> Tensor:
        """root mean square way within k steps [B]"""
        far = (x[:, k:].float() - x[:, :-k].float()).square().sum(-1, keepdim=True) * m[:, k:]
        return (far.sum((1, 2, 3)) / (m[:, k:].sum((1, 2, 3)) * x.shape[2]).clamp_min(1) + (least * unit) ** 2).sqrt()

    def moving(st: dict[str, Tensor]) -> list[tuple[str, Tensor]]:
        a, p = st["body"], st["palm_rot"].flatten(-2)  # neck, then shoulder, elbow, wrist of the left and the right by turns, face
        return [("arms", a[:, :, 1:7:2]), ("arms", a[:, :, 2:7:2]), ("palms", p[:, :, :1]), ("palms", p[:, :, 1:]), ("fingers", st["lhand_c"]), ("fingers", st["rhand_c"])]

    scales = [spread, *(lambda x, unit, k=k: reach(x, unit, k) for k in lags if k < mask.shape[1])]
    return torch.stack([(f(x, units[k]) / f(y, units[k])).log().square() for f in scales for (k, x), (_, y) in zip(moving(pred), moving(ref), strict=True)]).mean()


def another(texts: list[str], rng: np.random.Generator) -> list[int]:
    """for every clip the place of a random other one with another sentence (its own place if there is none)"""
    out = []
    for i, t in enumerate(texts):
        free = [k for k, u in enumerate(texts) if u != t]
        out.append(int(rng.choice(free)) if free else i)
    return out


def count_loss(expected: Tensor, tokens: Tensor, among: Tensor | None = None) -> Tensor:
    """Poisson likelihood of the number of tokens (half the deviance, 0 = exact): its best answer is the mean number, so the
    clips as a whole come out as long as real ones, and a long clip may be off by more than a short one. among [B]: only these clips"""
    u, n = expected.float(), tokens.float()
    w = torch.ones_like(u) if among is None else among.to(u.dtype)
    return ((u - n + n * (n / u).log()) * w).sum() / w.sum().clamp_min(1)
