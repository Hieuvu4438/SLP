"""Reproducible joint-patch policies for the v2 controlled masking study."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..masks import ARM
from ..pose import PARTS

FAMILIES = ("H", "Hs", "F", "J", "C", "W", "T", "S", "B", "S0", "B0", "E(T)", "R")
POLICIES = {
    "C0": dict(H=30, C=25, S=25, B=15, R=5),
    "C1": dict(H=30, C=25, S0=25, B0=15, R=5),
    "C2": dict(H=30, C=25, S=25, B0=15, R=5),
    "C3": dict(H=30, C=25, S0=25, B=15, R=5),
    "C4": dict(H=30, C=25, T=40, R=5),
    "C5": dict(Hs=30, F=25, T=40, R=5),
    "C6": dict(J=55, T=40, R=5),
    "C7": dict(H=30, W=25, T=40, R=5),
    "C8": {"H": 30, "C": 25, "E(T)": 40, "R": 5},
    "J95": dict(J=95, R=5),
    "T95": dict(T=95, R=5),
    "Hs-F-W-T": dict(Hs=25, F=20, W=25, T=25, R=5),
    "H-C_hand-W-T": dict(H=25, C_hand=20, W=20, T=30, R=5),
    "J-Hs": dict(J=70, Hs=25, R=5),
    **{f"{f}-only": {f: 100} for f in ("J", "R", "H", "C", "T", "F")},
}
CHAINS = np.arange(10, 40).reshape(10, 3)
JOINTS = np.arange(40)


def rng_for(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8],
                                                "little"))


def policy(name, custom=None):
    """Resolve named or explicitly configured weighted mixtures in sampling order."""
    weights = dict(POLICIES[name] if custom is None else custom)
    if (not weights or set(weights).difference((*FAMILIES, "C_hand"))
            or any(type(x) not in (int, float) or not np.isfinite(x) or x <= 0
                   for x in weights.values()) or not np.isclose(sum(weights.values()), 100)):
        raise ValueError("A policy must allocate 100% across known mask families")
    if custom is not None:
        weights = {k: weights[k] for k in (*FAMILIES, "C_hand") if k in weights}
    return weights


@dataclass
class Mask:
    hidden: np.ndarray
    requested: str
    effective: str
    fallback: bool
    span: int
    attempts: int

    def record(self, observed, fps, patch, offset):
        target = self.hidden & observed
        n = int(target.sum())
        return {
            "requested": self.requested, "effective": self.effective, "fallback": self.fallback,
            "target_slots": n, "ratio": n / int(observed.sum()),
            "visible_fraction": 1 - n / int(observed.sum()),
            "part_counts": [int(target[:, part].sum()) for part in PARTS],
            "span_seconds_nominal": self.span * patch / fps, "attempts": self.attempts,
            "crop_offset": offset, "mask_sha256": hashlib.sha256(
                np.asarray(target.shape, dtype="<i8").tobytes() + np.packbits(target).tobytes()
            ).hexdigest(),
        }


def length_bin(k):
    return (k - 1) // 16


def select_bank(bank, k):
    """Use the nearest precomputed length bucket when a crop length is uncommon."""
    if not bank:
        return ()
    q = str(length_bin(k))
    return bank.get(q) or bank[min(bank, key=lambda b: (abs(int(b) - int(q)), int(b)))]


def block(k, start, span, joints=JOINTS):
    m = np.zeros((k, 40), dtype=bool)
    m[start:start + span, joints] = True
    return m


def fractional_span(k, rng, a, b, anchors=1):
    return min(k - anchors, max(1, round(k * rng.uniform(a, b))))


def temporal(k, rng, fps, patch, energy=None):
    a, b = ((.2, .4), (.5, .8), (.9, 1.5))[rng.integers(3)]
    n = min(k - 2, int(.6 * k), max(1, round(rng.uniform(a, b) * fps / patch)))
    if n < 1:
        return None
    starts = np.arange(1, k - n)
    probabilities = None
    if energy is not None and rng.random() < .5:
        score = energy[starts + n // 2].clip(0)
        if np.isfinite(score).all() and score.sum() > 0:
            probabilities = score / score.sum()
    return block(k, int(rng.choice(starts, p=probabilities)), n), n


def spatial(family, k, rng):
    if family == "J":
        n = rng.integers(8, 13)
        body = 2 + (n >= 11)
        left = (n - body) // 2
        right = n - body - left
        if rng.random() < .5:
            left, right = right, left
        joints = np.concatenate([rng.choice(JOINTS[p], count, replace=False)
                                 for p, count in zip(PARTS, (body, left, right), strict=True)])
        return block(k, 0, k, joints), k, None
    side = rng.integers(2)
    hand = JOINTS[PARTS[side + 1]]
    if family == "F":
        n = rng.integers(1, 4)
        first = rng.choice(5) + 5 * side
        rest = rng.choice(np.delete(np.arange(10), first), n - 1, replace=False)
        joints = CHAINS[np.r_[first, rest]].ravel()
        return block(k, 0, k, joints), k, None
    if family in {"H", "Hs"}:
        joints = hand.reshape(5, 3)[rng.choice(5, rng.integers(1, 3), replace=False)].ravel()
        n = fractional_span(k, rng, .25, .60) if family == "Hs" or rng.random() < .70 else k
        anchor = joints if n != k else None
    else:
        wrist_chain = family == "W" or (family == "C" and rng.random() < .25)
        joints = np.array(ARM[side][-rng.integers(1, 4):]) if wrist_chain else hand
        n = fractional_span(k, rng, .20, .50)
        anchor = hand if not wrist_chain else joints
    if n < 1:
        return None
    return block(k, rng.integers(k - n + 1), n, joints), n, anchor


def segment_template(family, k, events, rng, fps, patch):
    """Sample relative hidden offsets and the placement to which they are aligned."""
    base = family[0]
    if base == "B":
        if not events or k < 3:
            return None
        n = min(k - 2, max(1, round(rng.uniform(.20, .60) * fps / patch)))
        center = int(rng.choice(events)) + rng.integers(-1, 2)
        return (int(np.clip(center - n // 2, 1, k - n - 1)), n, list(range(n)))
    edges = [0, *events, k]
    eligible = [(s, e) for s, e in zip(edges, edges[1:], strict=False) if e - s >= 3]
    if not eligible or not events:
        return None
    s, e = eligible[rng.integers(len(eligible))]
    s = int(np.clip(s + rng.integers(-1, 2), 0, k - 3))
    e = int(np.clip(e + rng.integers(-1, 2), s + 3, k))
    n = e - s
    if rng.random() < .70:
        anchors = {0, n - 1}
        if n >= 4:
            anchors.add(n // 2)
        offsets = [i for i in range(n) if i not in anchors]
    else:
        width = fractional_span(n, rng, .30, .60, 2)
        start = rng.integers(1, n - width)
        offsets = list(range(start, start + width))
    return s, n, offsets


def event_mask(family, k, observed, events, rng, fps, patch, bank, placement_rng):
    base = family[0]
    template = segment_template(family, k, events, rng, fps, patch)
    effective = family if template is not None else base + "0"
    if template is None:
        templates = [(n, offsets) for n, offsets in select_bank(bank.get(base, {}), k)
                     if n <= k - (2 if base == "B" else 0)]
        if not templates:
            return None
        n, offsets = templates[rng.integers(len(templates))]
        start = -1
    else:
        start, n, offsets = template
    if effective.endswith("0"):
        edge = int(base == "B")
        starts = np.arange(edge, k - n + 1 - edge)
        # Pair placements by effective severity, including clips with missing joints.
        if start >= 0:
            count = observed[start + np.asarray(offsets)].sum(0)
            starts = np.array([i for i in starts
                               if np.array_equal(observed[i + np.asarray(offsets)].sum(0), count)])
        others = starts[starts != start]
        if len(others):
            start = int(placement_rng.choice(others))
        elif not len(starts):
            return None
    hidden = np.zeros((k, 40), dtype=bool)
    hidden[start + np.asarray(offsets)] = True
    return hidden, n, effective


def random_mask(observed, rng, ratio, matched=None):
    """Select joint-patch slots, optionally preserving the requested three part counts."""
    limit = int(np.floor(.80 * observed.sum()))
    n = min(limit, max(2, round(observed.sum() * ratio)))
    if limit < 2:
        raise ValueError("Too few observed slots for a legal random mask")
    if matched is not None and 2 <= sum(matched) <= limit:
        m = np.zeros_like(observed)
        for part, count in zip(PARTS, matched, strict=True):
            region = np.zeros_like(observed)
            region[:, part] = observed[:, part]
            slots = np.flatnonzero(region)
            m.flat[rng.choice(slots, min(count, len(slots)), replace=False)] = True
        if m.sum() >= 2:
            return m
    slots = np.flatnonzero(observed)
    m = np.zeros_like(observed)
    m.flat[rng.choice(slots, n, replace=False)] = True
    return m


def legal(hidden, observed, family, anchor=None):
    targets = hidden & observed
    context = ~hidden & observed
    if targets.sum() < 2 or context.sum() < max(1, .20 * observed.sum()):
        return False
    if anchor is not None and not context[:, anchor].any():
        return False
    if family in {"T", "E(T)", "B", "B0", "S", "S0"}:
        where = np.flatnonzero(targets.any(-1))
        return context[:where[0]].any() and context[where[-1] + 1:].any()
    return True


def sample(observed, weights, *, key, fps, patch, events=(), energy=None, bank=None,
           part_matched=False):
    """Draw one family with independent RNG streams for pairing and data exposure."""
    k = len(observed)
    bank = bank or {}
    choice = rng_for(*key, "family")
    family = str(choice.choice(list(weights), p=np.asarray(list(weights.values())) / 100))
    paired = {"S0": "S", "B0": "B", "E(T)": "T"}.get(family, family)
    random_bank = select_bank(bank.get("R", {}), k)
    last_hidden = None
    for attempt in range(10):
        draw = rng_for(*key, paired, attempt)
        anchor = None
        effective = family
        if family in {"S", "B", "S0", "B0"}:
            proposal = event_mask(family, k, observed, events, draw, fps, patch, bank,
                                  rng_for(*key, family, "placement", attempt))
            if proposal is None:
                continue
            hidden, span, effective = proposal
        elif family in {"T", "E(T)"}:
            proposal = temporal(k, draw, fps, patch, energy if family == "E(T)" else None)
            if proposal is None:
                continue
            hidden, span = proposal
        elif family == "R":
            ratio, *parts = random_bank[draw.integers(len(random_bank))] if random_bank else (.10,)
            hidden, span = random_mask(observed, draw, ratio, parts[:3] if part_matched else None), 0
        else:
            proposal = spatial(family, k, draw)
            if proposal is None:
                continue
            hidden, span, anchor = proposal
        last_hidden = hidden
        if legal(hidden, observed, effective, anchor):
            return Mask(hidden, family, effective, effective != family, span, attempt + 1)
    # Match the last attempted severity without exceeding the visible-fraction floor.
    targets = observed & last_hidden if last_hidden is not None else None
    ratio = float(targets.sum() / max(1, observed.sum())) if targets is not None else .10
    counts = [int(targets[:, p].sum()) for p in PARTS] if targets is not None else None
    hidden = random_mask(observed, rng_for(*key, paired, "fallback"), ratio, counts)
    if not legal(hidden, observed, "R"):
        raise ValueError(f"No legal mask for {key}")
    return Mask(hidden, family, "R", True, 0, 10)


def motion_metadata(angular, wrist, indices, source_fps, patch, threshold=None):
    """Build train-calibrated motion-event landmarks and robust saliency on native time."""
    dt = np.diff(indices) / source_fps
    if len(dt) < 2 or np.any(dt <= 0):
        return (), np.zeros((len(indices) + patch - 1) // patch), np.zeros(0)
    # Mask unavailable measurements before averaging; filled rotations are not events.
    def scaled_rate(delta):
        valid = np.isfinite(delta)
        speed = np.where(valid, delta, 0).sum(-1) / np.maximum(1, valid.sum(-1)) / dt
        scale = np.quantile(speed, .95)
        return np.clip(speed / max(scale, 1e-8), 0, 1)

    energy = .5 * (scaled_rate(angular) + scaled_rate(wrist))
    smooth = np.convolve(np.pad(energy, (1, 1), mode="edge"), [.25, .50, .25], mode="valid")
    frame_energy = np.r_[smooth[0], smooth]
    patch_energy = np.maximum.reduceat(frame_energy, np.arange(0, len(indices), patch))
    events = []
    if threshold is not None and np.ptp(smooth) > 1e-6:
        candidates = np.flatnonzero((smooth[1:-1] <= smooth[:-2])
                                    & (smooth[1:-1] < smooth[2:])
                                    & (smooth[1:-1] <= threshold)) + 2
        for frame in sorted(candidates, key=lambda i: frame_energy[i]):
            k = frame // patch
            if 3 <= k <= len(patch_energy) - 3 and all(abs(k - p) >= 3 for p in events):
                events.append(k)
    return tuple(sorted(events)), patch_energy, smooth


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["requested"]].append(row)
    return {f: {"count": len(rows), "fallback_fraction": float(np.mean([r["fallback"] for r in rows])),
                "mean_ratio": float(np.mean([r["ratio"] for r in rows])),
                "part_counts": np.array([r["part_counts"] for r in rows]).sum(0).tolist()}
            for f, rows in grouped.items()}
