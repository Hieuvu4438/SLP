"""GRM source masks (file 06 §5.1, protocol 07 §8.3): ``G0`` and ``Gnear``.

A relation edge names *which rotation sources to hide* and which reference must stay visible:

* ``HH``  L wrist - R wrist vector: hide one side's collar/shoulder/elbow chain, keep the other
  arm chain and the torso.
* ``HB``  wrist - torso vector: hide one side's collar/shoulder/elbow chain, keep the torso.
* ``FF``  thumb tip - index/middle tip: hide one finger chain (thumb, index or middle), keep the
  paired chain of the same hand as the reference.

The wrist rotation is never in the hidden set for HH/HB: it does not move the wrist centre, so
hiding it alone could not hide the relation (verified dependency of SMPL-X FK).

``G0`` draws family (1/3 each), edge and window uniformly; ``Gnear`` uses the same streams but
weights edge-windows by ``.5 uniform + .5 softmax(-d_norm / tau)`` of the train-normalized
physical distance of the edge (FK proximity; never a model input, no contact claim).  Both
share the family draw, the span and the Gumbel noise, so they differ only in placement.  A
relation-uniform ``Gs`` has the same mask law as ``G0`` under a rotation target and is not a
separate family (file 06 §5.1: "do not train both").
"""

import numpy as np

from ..v2_controlled_native25.masks import block

SPAN_SECONDS = (.16, .24, .32)
FAMILIES = ("HH", "HB", "FF")
# Body slots: 0 neck, 1/2 L/R collar, 3 head, 4/5 L/R shoulder, 6/7 L/R elbow, 8/9 L/R wrist.
ARM = {0: (1, 4, 6), 1: (2, 5, 7)}
TORSO = (0, 3)
# Hand slots (SMPL-X order per hand): index 0-2, middle 3-5, pinky 6-8, ring 9-11, thumb 12-14.
CHAIN = {"index": (0, 1, 2), "middle": (3, 4, 5), "thumb": (12, 13, 14)}
HAND_OFFSET = {0: 10, 1: 25}


def finger(side, name):
    return tuple(HAND_OFFSET[side] + j for j in CHAIN[name])


def edges():
    """(family, edge id, hidden slots, reference slots) for every relation edge."""
    rows = []
    for side in (0, 1):
        rows.append(("HH", f"HH_{'LR'[side]}", ARM[side], ARM[1 - side] + TORSO))
        rows.append(("HB", f"HB_{'LR'[side]}", ARM[side], TORSO))
        for other in ("index", "middle"):
            for hidden, ref in (("thumb", other), (other, "thumb")):
                rows.append(("FF", f"FF_{'LR'[side]}_{hidden}_{ref}", finger(side, hidden),
                             finger(side, ref)))
    return rows


EDGES = edges()


def distance_key(edge_id):
    """Sidecar distance track of an edge (the relation, independent of which end is hidden)."""
    family, side, *rest = edge_id.split("_")
    if family == "HH":
        return "HH"
    if family == "HB":
        return f"HB_{side}"
    other = rest[1] if rest[0] == "thumb" else rest[0]
    return f"FF_{side}_{other}"


def proposal(observed, key_rng, *, fps, patch, family_rng, mode, distances=None, tau=1.0):
    """One G0/Gnear mask; returns (hidden, span, reference slots, edge id) or ``None``."""
    k = len(observed)
    family = FAMILIES[int(family_rng.integers(3))]
    n = max(1, round(float(family_rng.choice(SPAN_SECONDS)) * fps / patch))
    if k - n < 2:
        return None
    options = [(e, s) for e in EDGES if e[0] == family for s in range(1, k - n)]
    u = key_rng.uniform(size=len(options))  # shared noise for the G0/Gnear pair
    gumbel = -np.log(-np.log(np.clip(u, 1e-7, 1 - 1e-7)))
    weights = np.full(len(options), 1 / len(options))
    if mode == "Gnear":
        if distances is None:
            raise ValueError("Gnear requires train-normalized relation distances")
        d = np.array([window_mean(distances.get(distance_key(e[1])), s, n) for e, s in options])
        known = np.isfinite(d)
        soft = np.zeros(len(options))
        if known.any():
            z = np.where(known, -d / tau, -np.inf)
            z -= z[known].max()
            soft = np.where(known, np.exp(z), 0.)
            soft /= soft.sum()
            weights = .5 * weights + .5 * soft
    (fam, edge, hidden_slots, reference), start = options[int(np.argmax(np.log(weights) + gumbel))]
    return block(k, start, n, list(hidden_slots)), n, list(reference), edge


def window_mean(track, start, n):
    if track is None:
        return np.nan
    v = np.asarray(track, dtype=float)[start:start + n]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def relation_distances(geometry, rotations, available):
    """Per-frame physical edge distances (meters) from raw FK; NaN where unobserved."""
    import torch

    with torch.no_grad():
        pos = geometry.wrist_tracks(rotations)                     # [T, 2, 3] body-relative
        tips = geometry.local_fingertips(geometry.points(rotations))  # [T, 2, 5, 3] wrist frame
    ok = available.all(-1).cpu().numpy()
    out = {"HH": (pos[:, 0] - pos[:, 1]).norm(dim=-1).cpu().numpy()}
    for side, name in ((0, "L"), (1, "R")):
        out[f"HB_{name}"] = pos[:, side].norm(dim=-1).cpu().numpy()
        for idx, other in ((1, "index"), (2, "middle")):
            out[f"FF_{name}_{other}"] = (tips[:, side, 0] - tips[:, side, idx]).norm(
                dim=-1).cpu().numpy()
    return {k: np.where(ok, v, np.nan) for k, v in out.items()}


def distance_scales(tracks):
    """Train robust scale (median of positive distances) per relation track."""
    keys = sorted({k for t in tracks for k in t})
    scales = {}
    for k in keys:
        v = np.concatenate([np.asarray(t[k], dtype=float) for t in tracks if k in t])
        v = v[np.isfinite(v) & (v > 0)]
        scales[k] = float(np.median(v)) if len(v) else float("nan")
    return scales


def normalized(track, scales):
    return {k: np.asarray(v, dtype=float) / scales[k] for k, v in track.items()
            if k in scales and np.isfinite(scales[k]) and scales[k] > 0}
