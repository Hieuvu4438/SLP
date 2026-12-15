"""Time-varying frame-level multi-masking policies for MoRAE V3 Sign-JEPA (Direction 1 / R1).

Operates on MoRAE's 42 SMPL-X signing groups (``core/data.py``):
  0..9   upper body: neck, l_collar, r_collar, head, l_shoulder, r_shoulder,
                     l_elbow, r_elbow, l_wrist, r_wrist
  10..24 left hand:  5 finger chains x 3 joints (index, middle, pinky, ring, thumb)
  25..39 right hand: 5 finger chains x 3 joints
  40..41 face:       jaw (40), expression (41) -- never hidden when ``manual_only=True``.

Core primitives (matching Protocol 07/08 at frame granularity p = 1):
* ``J``   Whole-joint trajectory: 8-12 of 40 manual joints stratified across body (2-3) and
          left/right hands (3-5 each), hidden for the entire valid clip.
* ``H``   HAM: 70% partial-span (.25-.60 of clip, >=1 temporal anchor) of 1-2 finger chains
          on one side; 30% whole-clip of the same 1-2 finger chains.
* ``C_h`` Hand-only CAM: all 15 finger joints of one side over .20-.50 of the clip, keeping
          the wrist (in body) and visible target-hand anchors before and after the gap.
* ``W``   WAM: nested arm chain {wrist}, {elbow, wrist} or {shoulder, elbow, wrist} of one side
          (equiprobable) over .20-.50 of the clip, keeping fingers and arm temporal anchors.
* ``T``   TBM: contiguous temporal gap across all 40 manual joints (.2-.4s, .5-.8s, .9-1.5s
          equiprobable, clamped <= 0.6*T) with visible context on both sides.
* ``R``   Random joint-frame mask matching a target severity ratio.

One family is sampled categorically per clip (never a union of families). Padded frames
``t >= length`` are always False.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..core.data import BODY_JOINTS, LHAND_GROUPS, N_GROUPS, RHAND_GROUPS

N_MANUAL = 40
BODY_IDX = np.arange(0, 10, dtype=np.int64)
LHAND_IDX = np.asarray(LHAND_GROUPS, dtype=np.int64)
RHAND_IDX = np.asarray(RHAND_GROUPS, dtype=np.int64)
MANUAL_IDX = np.arange(N_MANUAL, dtype=np.int64)
PARTS = (slice(0, 10), slice(10, 25), slice(25, 40))

_BODY = {name: i for i, name in enumerate(BODY_JOINTS)}
# Nested arm chains ordered proximal -> distal so ARM[side][-k:] gives wrist / elbow+wrist / full.
ARM_CHAINS: dict[int, tuple[int, int, int]] = {
    0: (_BODY["left_shoulder"], _BODY["left_elbow"], _BODY["left_wrist"]),
    1: (_BODY["right_shoulder"], _BODY["right_elbow"], _BODY["right_wrist"]),
}
FINGER_CHAINS = {
    0: LHAND_IDX.reshape(5, 3),
    1: RHAND_IDX.reshape(5, 3),
}

CORE_FAMILIES = ("J", "H", "C_h", "W", "T")
SUPPORTED_FAMILIES = (*CORE_FAMILIES, "R")

PRESETS: dict[str, dict[str, float]] = {
    "J-C_h-W": {"J": 100.0 / 3, "C_h": 100.0 / 3, "W": 100.0 / 3},
    "J-H-C_h": {"J": 100.0 / 3, "H": 100.0 / 3, "C_h": 100.0 / 3},
    "J-C_h": {"J": 50.0, "C_h": 50.0},
    "J-W": {"J": 50.0, "W": 50.0},
    "H-C_h-W": {"H": 100.0 / 3, "C_h": 100.0 / 3, "W": 100.0 / 3},
    "REF5": {f: 20.0 for f in CORE_FAMILIES},
    "J-only": {"J": 100.0},
    "H-only": {"H": 100.0},
    "C_h-only": {"C_h": 100.0},
    "W-only": {"W": 100.0},
    "T-only": {"T": 100.0},
    "R-only": {"R": 100.0},
}


@dataclass(frozen=True)
class MaskDraw:
    hidden: np.ndarray  # [T, 40] bool
    requested: str
    effective: str
    fallback: bool
    span: int
    attempts: int


def rng_for(*key) -> np.random.Generator:
    digest = hashlib.sha256(repr(key).encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "little"))


def resolve_policy(name: str, weights: dict[str, float] | None = None) -> dict[str, float]:
    """Validate and normalize family sampling percentages summing to 100."""
    if weights is None:
        if name in PRESETS:
            raw = dict(PRESETS[name])
        else:
            parts = name[:-5].split("-") if name.endswith("-only") else name.split("-")
            if not parts or any(f not in SUPPORTED_FAMILIES for f in parts) or len(set(parts)) != len(parts):
                raise ValueError(f"Unknown multimask policy {name!r}")
            raw = {f: 100.0 / len(parts) for f in parts}
    else:
        raw = {str(k): float(v) for k, v in weights.items()}
    if not raw or any(f not in SUPPORTED_FAMILIES for f in raw):
        raise ValueError(f"Unsupported mask families in {raw}; expected subset of {SUPPORTED_FAMILIES}")
    if any(not np.isfinite(v) or v <= 0 for v in raw.values()):
        raise ValueError(f"Mask policy weights must be positive and finite: {raw}")
    total = sum(raw.values())
    if not np.isclose(total, 100.0) and not np.isclose(total, 1.0):
        raise ValueError(f"Mask policy weights must sum to 100 (or 1.0), got {total}")
    scale = 100.0 / total
    order = SUPPORTED_FAMILIES
    return {f: raw[f] * scale for f in order if f in raw}


def _block(t: int, start: int, span: int, joints: np.ndarray) -> np.ndarray:
    m = np.zeros((t, N_MANUAL), dtype=bool)
    m[start:start + span, joints] = True
    return m


def _fractional_span(t: int, rng: np.random.Generator, lo: float, hi: float, anchors: int = 1) -> int:
    return min(t - anchors, max(1, round(t * float(rng.uniform(lo, hi)))))


def _both_sides_visible(hidden: np.ndarray, joints: np.ndarray) -> bool:
    context = (~hidden)[:, joints].any(-1)
    rows = np.flatnonzero(hidden[:, joints].any(-1))
    return bool(len(rows)) and bool(context[:rows[0]].any()) and bool(context[rows[-1] + 1:].any())


def _legal(hidden: np.ndarray, family: str, anchor: np.ndarray | None = None) -> bool:
    total = hidden.size
    targets = int(hidden.sum())
    context = total - targets
    if targets < 2 or context < max(1, 0.20 * total):
        return False
    if anchor is not None and not (~hidden)[:, anchor].any():
        return False
    if family == "T":
        rows = np.flatnonzero(hidden.any(-1))
        return bool(len(rows)) and bool((~hidden)[:rows[0]].any()) and bool((~hidden)[rows[-1] + 1:].any())
    return True


def _random_mask(t: int, rng: np.random.Generator, ratio: float,
                 part_counts: list[int] | None = None) -> np.ndarray:
    total = t * N_MANUAL
    limit = int(np.floor(0.80 * total))
    if limit < 2:
        raise ValueError(f"Clip length {t} too short for a legal mask")
    if part_counts is not None and 2 <= sum(part_counts) <= limit:
        m = np.zeros((t, N_MANUAL), dtype=bool)
        for sl, count in zip(PARTS, part_counts, strict=True):
            if count <= 0:
                continue
            region = np.zeros((t, N_MANUAL), dtype=bool)
            region[:, sl] = True
            slots = np.flatnonzero(region)
            m.flat[rng.choice(slots, min(count, len(slots)), replace=False)] = True
        if int(m.sum()) >= 2:
            return m
    n = min(limit, max(2, round(total * ratio)))
    m = np.zeros((t, N_MANUAL), dtype=bool)
    m.flat[rng.choice(total, n, replace=False)] = True
    return m


def _propose(family: str, t: int, rng: np.random.Generator, fps: float,
             random_ratio: float) -> tuple[np.ndarray, int, np.ndarray | None] | None:
    if family == "J":
        n = int(rng.integers(8, 13))
        body = 2 + int(n >= 11)
        left = (n - body) // 2
        right = n - body - left
        if rng.random() < 0.5:
            left, right = right, left
        joints = np.concatenate([
            rng.choice(BODY_IDX, body, replace=False),
            rng.choice(LHAND_IDX, left, replace=False),
            rng.choice(RHAND_IDX, right, replace=False),
        ])
        return _block(t, 0, t, joints), t, None

    if family == "H":
        side = int(rng.integers(2))
        n_chains = int(rng.integers(1, 3))
        chosen = rng.choice(5, n_chains, replace=False)
        joints = FINGER_CHAINS[side][chosen].ravel()
        span = _fractional_span(t, rng, 0.25, 0.60) if rng.random() < 0.70 else t
        if span < 1:
            return None
        start = int(rng.integers(t - span + 1))
        return _block(t, start, span, joints), span, (joints if span < t else None)

    if family == "C_h":
        side = int(rng.integers(2))
        hand = LHAND_IDX if side == 0 else RHAND_IDX
        span = _fractional_span(t, rng, 0.20, 0.50)
        if span < 1:
            return None
        # Keep >= 1 visible frame of the target hand before AND after the gap when feasible.
        start = int(rng.integers(1, t - span)) if t - span >= 2 else int(rng.integers(t - span + 1))
        return _block(t, start, span, hand), span, hand

    if family == "W":
        side = int(rng.integers(2))
        depth = int(rng.integers(1, 4))  # 1: wrist, 2: elbow+wrist, 3: shoulder+elbow+wrist
        joints = np.asarray(ARM_CHAINS[side][-depth:], dtype=np.int64)
        span = _fractional_span(t, rng, 0.20, 0.50)
        if span < 1:
            return None
        start = int(rng.integers(t - span + 1))
        return _block(t, start, span, joints), span, joints

    if family == "T":
        lo, hi = ((0.2, 0.4), (0.5, 0.8), (0.9, 1.5))[int(rng.integers(3))]
        span = min(t - 2, int(0.6 * t), max(1, round(float(rng.uniform(lo, hi)) * fps)))
        if span < 1:
            return None
        start = int(rng.integers(1, t - span))
        return _block(t, start, span, MANUAL_IDX), span, None

    if family == "R":
        return _random_mask(t, rng, random_ratio), 0, None

    raise ValueError(f"Unknown family {family!r}")


def sample_clip_mask(length: int, weights: dict[str, float], *, key: tuple,
                     fps: float = 25.0, random_ratio: float = 0.16) -> MaskDraw:
    """Sample one categorical family for a clip of ``length`` valid frames."""
    if length < 1:
        raise ValueError(f"Clip length must be positive, got {length}")
    names = list(weights)
    probs = np.asarray([weights[f] for f in names], dtype=float)
    probs = probs / probs.sum()
    family = str(rng_for(*key, "family").choice(names, p=probs))

    last_hidden: np.ndarray | None = None
    one_sided: MaskDraw | None = None
    for attempt in range(10):
        rng = rng_for(*key, family, attempt)
        prop = _propose(family, length, rng, fps, random_ratio)
        if prop is None:
            continue
        hidden, span, anchor = prop
        last_hidden = hidden
        if not _legal(hidden, family, anchor):
            continue
        if family == "C_h" and length - span >= 2 and not _both_sides_visible(hidden, anchor):
            if one_sided is None:
                one_sided = MaskDraw(hidden, family, family, False, span, attempt + 1)
            continue
        return MaskDraw(hidden, family, family, False, span, attempt + 1)

    if one_sided is not None:
        return one_sided

    # Legal matched-severity random fallback (never silently accept all-masked or empty target).
    ratio = float(last_hidden.mean()) if last_hidden is not None else 0.10
    counts = [int(last_hidden[:, sl].sum()) for sl in PARTS] if last_hidden is not None else None
    fallback = _random_mask(length, rng_for(*key, family, "fallback"), ratio, counts)
    if not _legal(fallback, "R"):
        raise ValueError(f"No legal mask for length={length}, key={key}")
    return MaskDraw(fallback, family, "R", True, 0, 10)


class MultiMaskPolicy:
    """Batch sampler producing ``[B, T, 42]`` bool masks for ``MultiMaskSignJEPA``."""

    def __init__(self, name: str = "J-C_h-W", weights: dict[str, float] | None = None, *,
                 fps: float = 25.0, manual_only: bool = True, random_ratio: float = 0.16):
        self.name = str(name)
        self.weights = resolve_policy(name, weights)
        self.fps = float(fps)
        self.manual_only = bool(manual_only)
        self.random_ratio = float(random_ratio)
        if not self.manual_only:
            raise ValueError("MultiMaskPolicy keeps face groups (40, 41) unmasked (manual_only=True)")
        self.sha256 = hashlib.sha256(json.dumps({
            "name": self.name,
            "weights": {k: round(v, 12) for k, v in sorted(self.weights.items())},
            "fps": self.fps,
            "manual_only": self.manual_only,
            "random_ratio": self.random_ratio,
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def sample_batch(self, lengths: Tensor, *, seed: int, draw_index: int = 0,
                     max_len: int | None = None) -> tuple[Tensor, dict[str, float]]:
        """Return ``[B, T, 42]`` bool mask (True = hidden) and batch audit summary."""
        b = len(lengths)
        t_max = int(max_len if max_len is not None else int(lengths.max()))
        mask = torch.zeros((b, t_max, N_GROUPS), dtype=torch.bool)
        ratios, fallbacks = [], []
        counts = {f: 0 for f in self.weights}
        for i in range(b):
            n = int(lengths[i])
            draw = sample_clip_mask(n, self.weights, key=(seed, draw_index, i, n),
                                    fps=self.fps, random_ratio=self.random_ratio)
            mask[i, :n, :N_MANUAL] = torch.from_numpy(draw.hidden)
            ratios.append(float(draw.hidden.mean()))
            fallbacks.append(float(draw.fallback))
            if draw.requested in counts:
                counts[draw.requested] += 1
        stats = {
            "mask_ratio": float(np.mean(ratios)) if ratios else 0.0,
            "fallback_rate": float(np.mean(fallbacks)) if fallbacks else 0.0,
            **{f"frac_{f}": counts[f] / max(1, b) for f in self.weights},
        }
        return mask, stats
