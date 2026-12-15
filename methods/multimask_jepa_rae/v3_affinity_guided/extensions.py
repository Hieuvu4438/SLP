"""Conditional extension families and matched controls (protocol 07 §8, file 06 §3-§6).

* ``Cs``  short CAM: one side's 15 finger rotations over .16/.24/.32/.40 s, at least one fully
  visible patch of the same hand on each side, >= 80% of the hidden hand slots observed.
* ``Uj`` / ``Mj``  joint-patch placement pair (MAM).  Identical target count (ratio
  U[.08,.16] of observed slots), identical per-part integer allocation (proportional to
  available slots), identical Gumbel noise; only the weights differ:
  ``w = eta / n + (1 - eta) softmax(score / tau)`` with ``eta = 1`` for Uj (exactly uniform) and
  ``eta = .5`` for Mj.  Unknown scores receive zero motion weight but keep the uniform share.
* ``KA`` / ``KB``  kinematic-anchor pair (CATM-KIN): KA hides one all-joint window
  (.16/.24/.32 s) centred on an interior anchor patch, keeping the neighbouring anchors visible;
  KB hides 1-4 all-joint patches strictly between two adjacent anchors.  Protected patches are
  ``floor(frame / patch)`` relative to the crop.
* ``G0`` / ``Gnear``  relation source masks (see ``relations.py``).
* ``K0A`` / ``K0B`` matched controls: K0A relocates the KA template (same length, same
  eligibility, context on both sides) without using anchor identity; K0B applies the KB rule to
  pseudo-anchors with the same count, endpoints and spacing multiset (permuted gaps).

The sidecar (saliency, anchors) is metadata used only to place masks.  It is never an input
of the encoder, predictor or generator.
"""

import numpy as np

from ..pose import PARTS
from ..v2_controlled_native25.masks import JOINTS, block, legal, rng_for

CS_SECONDS = (.16, .24, .32, .40)
KA_SECONDS = (.16, .24, .32)
DEFAULTS = {"eta": .5, "tau": 1., "ratio_range": (.08, .16), "kb_patches": (1, 4)}


def _draw_cls():
    from .families import Draw
    return Draw


def largest_remainder(total, capacity):
    """Integer allocation proportional to ``capacity`` summing to ``total`` (capped)."""
    capacity = np.asarray(capacity, dtype=float)
    if capacity.sum() <= 0:
        return np.zeros(len(capacity), dtype=int)
    total = int(min(total, capacity.sum()))
    exact = total * capacity / capacity.sum()
    alloc = np.floor(exact).astype(int)
    order = np.argsort(-(exact - alloc), kind="stable")
    for i in order[:total - alloc.sum()]:
        alloc[i] += 1
    return np.minimum(alloc, capacity.astype(int))


def stable_softmax_known(scores, tau):
    """Softmax over finite scores; unknown units get zero; uniform if nothing is known."""
    scores = np.asarray(scores, dtype=float)
    known = np.isfinite(scores)
    if not known.any():
        return np.full(len(scores), 1 / len(scores))
    z = np.where(known, scores / tau, -np.inf)
    z = z - z[known].max()
    e = np.where(known, np.exp(z), 0.)
    return e / e.sum()


def joint_patch(observed, family, rng, saliency, options):
    eta = 1.0 if family == "Uj" else float(options.get("eta", DEFAULTS["eta"]))
    tau = float(options.get("tau", DEFAULTS["tau"]))
    lo, hi = options.get("ratio_range", DEFAULTS["ratio_range"])
    total_obs = int(observed.sum())
    ratio = rng.uniform(lo, hi)
    limit = int(np.floor(.80 * total_obs))
    total = min(limit, max(2, round(ratio * total_obs)))
    alloc = largest_remainder(total, [observed[:, p].sum() for p in PARTS])
    hidden = np.zeros_like(observed)
    for part, n in zip(PARTS, alloc, strict=True):
        region = np.zeros_like(observed)
        region[:, part] = observed[:, part]
        units = np.flatnonzero(region)
        u = rng.uniform(size=len(units))  # consumed identically for Uj and Mj
        if not len(units) or n == 0:
            continue
        gumbel = -np.log(-np.log(np.clip(u, 1e-7, 1 - 1e-7)))
        scores = (np.full(len(units), np.nan) if saliency is None
                  else np.asarray(saliency, dtype=float).reshape(-1)[units])
        weights = eta / len(units) + (1 - eta) * stable_softmax_known(scores, tau)
        keys = np.log(weights) + gumbel
        hidden.flat[units[np.argsort(-keys, kind="stable")[:n]]] = True
    return hidden, 0


def short_cam(observed, rng, fps, patch):
    k = len(observed)
    side = int(rng.integers(2))
    hand = JOINTS[PARTS[side + 1]]
    n = max(1, round(float(rng.choice(CS_SECONDS)) * fps / patch))
    if k - n < 2:
        return None
    start = int(rng.integers(1, k - n))
    hidden = block(k, start, n, hand)
    slots = hidden[:, hand]
    if (slots & observed[:, hand]).sum() < .8 * slots.sum():
        return None
    context = (~hidden & observed)[:, hand].any(-1)
    if not (context[:start].any() and context[start + n:].any()):
        return None
    return hidden, n


def anchor_window(k, anchors, rng, fps, patch):
    """KA template: centre, length and start; ``None`` when no interior anchor is feasible."""
    n = max(1, round(float(rng.choice(KA_SECONDS)) * fps / patch))
    interior = list(anchors[1:-1])
    if not interior:
        return None
    a = interior[int(rng.integers(len(interior)))]
    start = a - (n - 1) // 2
    others = [x for x in anchors if x != a]
    if start < 1 or start + n > k - 1 or any(start <= x < start + n for x in others):
        return None
    return a, n, start


def between_window(k, anchors, rng, options):
    lo, hi = options.get("kb_patches", DEFAULTS["kb_patches"])
    n = int(rng.integers(lo, hi + 1))
    pairs = [(a, b) for a, b in zip(anchors, anchors[1:]) if b - a - 1 >= 1]
    if not pairs:
        return None
    a, b = pairs[int(rng.integers(len(pairs)))]
    gap = b - a - 1
    n = min(n, gap)
    start = a + 1 + int(rng.integers(gap - n + 1))
    return n, start


def pseudo_anchors(anchors, rng):
    """Same endpoints, count and spacing multiset as the true anchors, gaps permuted."""
    anchors = list(anchors)
    if len(anchors) < 3:
        return anchors
    gaps = np.diff(anchors)
    return [int(v) for v in anchors[0] + np.r_[0, np.cumsum(rng.permutation(gaps))]]


def proposal(observed, family, key, attempt, fps, patch, sidecar, options):
    k = len(observed)
    if family == "Cs":
        return short_cam(observed, rng_for(*key, "Cs", attempt), fps, patch)
    if family in {"Uj", "Mj"}:
        saliency = None if sidecar is None else sidecar.get("saliency")
        if family == "Mj" and saliency is None:
            raise ValueError("Mj requires a train-calibrated saliency sidecar")
        return joint_patch(observed, family, rng_for(*key, "MAM", attempt), saliency, options)
    if family in {"G0", "Gnear"}:
        from .relations import proposal as relation
        made = relation(observed, rng_for(*key, "GRM-place", attempt), fps=fps, patch=patch,
                        family_rng=rng_for(*key, "GRM", attempt), mode=family,
                        distances=None if sidecar is None else sidecar.get("relations"),
                        tau=options.get("grm_tau", 1.0))
        return None if made is None else made[:3]
    anchors = None if sidecar is None else sidecar.get("anchors")
    if anchors is None:
        return None
    anchors = sorted(set(int(a) for a in anchors))
    if family in {"KA", "K0A"}:
        template = anchor_window(k, anchors, rng_for(*key, "KIN-A", attempt), fps, patch)
        if template is None:
            return None
        _, n, start = template
        if family == "K0A":
            starts = np.arange(1, k - n)
            others = starts[starts != start]
            place = rng_for(*key, "K0A-place", attempt)
            start = int(place.choice(others if len(others) else starts))
        return block(k, start, n), n
    if family in {"KB", "K0B"}:
        if family == "K0B":
            anchors = pseudo_anchors(anchors, rng_for(*key, "K0B-pseudo"))
        window = between_window(k, anchors, rng_for(*key, "KIN-B", attempt), options)
        if window is None:
            return None
        n, start = window
        return block(k, start, n), n
    raise ValueError(f"Unknown extension family {family}")


def sample(observed, family, *, key, fps, patch, sidecar=None, options=None):
    from .families import TEMPORAL, _fallback

    Draw = _draw_cls()
    options = DEFAULTS | (options or {})
    last = None
    for attempt in range(10):
        made = proposal(observed, family, key, attempt, fps, patch, sidecar, options)
        if made is None:
            continue
        hidden, span, *reference = made
        last = hidden
        rule = "T" if family in TEMPORAL else family
        anchor = (JOINTS[PARTS[1]] if hidden[:, PARTS[1]].any() else JOINTS[PARTS[2]]) \
            if family == "Cs" else (reference[0] if reference else None)
        if legal(hidden, observed, rule, anchor):
            return Draw(hidden, family, family, False, span, attempt + 1)
    return _fallback(observed, last, key, family)


def replacement_policies(background):
    """Matched extension rows on the best core background (07 §8.1, §8.2, §8.4).

    ``background`` maps family -> percent (sum 100).  Returns name -> weights.  MAM replaces half
    of a T slot (or 25% when no T is present); KIN replaces the whole T slot (or 25%);
    the X08-style factorial fixes the non-temporal background at 60% with two 20% slots.
    """
    bg = {f: float(w) for f, w in background.items()}
    if not np.isclose(sum(bg.values()), 100):
        raise ValueError("Background must sum to 100")
    rest = {f: w for f, w in bg.items() if f != "T"}

    def scaled(weights, mass):
        total = sum(weights.values())
        return {f: w * mass / total for f, w in weights.items()} if total else {}

    out = {}
    if "T" in bg:
        half = bg["T"] / 2
        for tag, fam in (("M0", "Uj"), ("M1", "Mj")):
            out[f"Ext-{tag}"] = rest | {"T": half, fam: half}
        for tag, (a, b) in (("K0", ("K0A", "K0B")), ("K1", ("KA", "KB"))):
            out[f"Ext-{tag}"] = rest | {a: bg["T"] / 2, b: bg["T"] / 2}
        for fam in ("KA", "KB", "K0A", "K0B"):
            out[f"Ext-{fam}-only"] = rest | {fam: bg["T"]}
    else:
        base = scaled(bg, 75.)
        for tag, fam in (("M0", "Uj"), ("M1", "Mj")):
            out[f"Ext-{tag}"] = base | {fam: 25.}
        for tag, (a, b) in (("K0", ("K0A", "K0B")), ("K1", ("KA", "KB"))):
            out[f"Ext-{tag}"] = base | {a: 12.5, b: 12.5}
        for fam in ("KA", "KB", "K0A", "K0B"):
            out[f"Ext-{fam}-only"] = base | {fam: 25.}
    core = scaled(rest, 60.) if rest else {}
    if core:
        for cell, (kin, mam) in {"00": (("K0A", "K0B"), "Uj"), "10": (("KA", "KB"), "Uj"),
                                 "01": (("K0A", "K0B"), "Mj"), "11": (("KA", "KB"), "Mj")}.items():
            out[f"Ext-X08-{cell}"] = core | {kin[0]: 10., kin[1]: 10., mam: 20.}
    base = scaled(bg, 75.)
    for fam in ("G0", "Gnear"):  # relation placement pair (§8.3), background 75% + 25%
        out[f"Ext-{fam}"] = base | {fam: 25.}
    if "C_h" in bg:
        out["Ext-Cs"] = {("Cs" if f == "C_h" else f): w for f, w in bg.items()}
    for name, weights in out.items():
        if not np.isclose(sum(weights.values()), 100):
            raise AssertionError(f"{name} does not sum to 100")
    return out
