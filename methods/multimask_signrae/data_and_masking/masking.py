"""Executable Multi-Mask Library v2 for SignRAE (R0, R0N, R1 p=1, R2 p=2).

Implements every mask family and candidate policy in 04_SSL_SLP_MultiMask_Integration.md §2
and 05_Fast_Candidate_Selection_Protocol.md §3 & §5:

Families:
    H, Hs, F, J, C, C_hand, W, T, S, B, S0, B0, E(T), R
Legacy trajectory comparators:
    legacy / R0_TRAJ  (SignRAE 42-group trajectory mixture, exact R0 parity)
    R0N_TRAJ          (SignRAE trajectory mixture restricted to 40 manual groups)

Candidate policies (each row sums to 100):
    C0..C8, J-only, R-only, H-only, C-only, T-only, F-only, J95, T95,
    Hs-F-W-T, H-C_hand-W-T, J-Hs, plus validated custom weights.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .data import (
    ARM_CHAINS,
    FINGER_CHAINS,
    MANUAL_PART_GROUPS,
    MANUAL_UNITS,
    N_GROUPS,
    N_MANUAL_GROUPS,
    UNITS,
    canonical_hash,
)

# Ordered so paired factorial families (T/E(T), S/S0, B/B0) occupy identical cumulative probability
# slots across C0/C1/C2/C3 and C4/C8 for exact common-random-numbers pairing.
FAMILIES = ("H", "Hs", "F", "J", "C", "W", "T", "E(T)", "S", "S0", "B", "B0", "R")
VALID_FAMILY_NAMES = ("H", "Hs", "F", "J", "C", "C_hand", "W", "T", "E(T)", "S", "S0", "B", "B0", "R")

POLICIES: dict[str, dict[str, float]] = {
    "C0": {"H": 30, "C": 25, "S": 25, "B": 15, "R": 5},
    "C1": {"H": 30, "C": 25, "S0": 25, "B0": 15, "R": 5},
    "C2": {"H": 30, "C": 25, "S": 25, "B0": 15, "R": 5},
    "C3": {"H": 30, "C": 25, "S0": 25, "B": 15, "R": 5},
    "C4": {"H": 30, "C": 25, "T": 40, "R": 5},
    "C5": {"Hs": 30, "F": 25, "T": 40, "R": 5},
    "C6": {"J": 55, "T": 40, "R": 5},
    "C7": {"H": 30, "W": 25, "T": 40, "R": 5},
    "C8": {"H": 30, "C": 25, "E(T)": 40, "R": 5},
    "J95": {"J": 95, "R": 5},
    "T95": {"T": 95, "R": 5},
    "Hs-F-W-T": {"Hs": 25, "F": 20, "W": 25, "T": 25, "R": 5},
    "H-C_hand-W-T": {"H": 25, "C_hand": 20, "W": 20, "T": 30, "R": 5},
    "J-Hs": {"J": 70, "Hs": 25, "R": 5},
    **{f"{f}-only": {f: 100} for f in ("J", "R", "H", "C", "T", "F")},
}

LEGACY_POLICIES = ("legacy", "R0_TRAJ", "R0N_TRAJ")
_CHAINS = np.asarray(FINGER_CHAINS, dtype=int)  # [10, 3]
_JOINTS = np.arange(N_MANUAL_GROUPS, dtype=int)


def rng_for(*key: Any) -> np.random.Generator:
    """Deterministic RNG stream keyed by normalized Python primitives."""
    normalized = tuple(
        int(x) if isinstance(x, (np.integer, int))
        else float(x) if isinstance(x, (np.floating, float))
        else str(x)
        for x in key
    )
    digest = hashlib.sha256(repr(normalized).encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "little"))


def resolve_policy(name: str, custom_weights: dict[str, float] | None = None) -> dict[str, float]:
    """Resolve and strictly validate a named or custom v2 mask policy."""
    if name in LEGACY_POLICIES:
        raise ValueError(f"{name!r} is a legacy trajectory policy, not a v2 family mixture")
    if custom_weights is not None:
        weights = dict(custom_weights)
    elif name in POLICIES:
        weights = dict(POLICIES[name])
    else:
        raise ValueError(
            f"Unknown mask policy {name!r}. Known: {sorted((*POLICIES, *LEGACY_POLICIES))}"
        )
    unknown = set(weights).difference(VALID_FAMILY_NAMES)
    if unknown:
        raise ValueError(f"Unknown mask families in policy {name!r}: {sorted(unknown)}")
    if not weights or any(
        not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) or v <= 0
        for v in weights.values()
    ):
        raise ValueError(f"Policy {name!r} weights must all be finite positive numbers")
    if not np.isclose(sum(weights.values()), 100.0, atol=1e-6):
        raise ValueError(f"Policy {name!r} weights must sum to 100, got {sum(weights.values())}")
    return {k: float(weights[k]) for k in VALID_FAMILY_NAMES if k in weights}


def policy_sha256(name: str, *, custom_weights: dict[str, float] | None = None,
                  manual_only: bool = True, part_matched_random: bool = False,
                  legacy_ratio: float = 0.3,
                  legacy_unit_probs: dict[str, float] | None = None) -> str:
    if name in LEGACY_POLICIES:
        spec = {
            "policy": name,
            "manual_only": bool(manual_only if name != "R0_TRAJ" else False),
            "ratio": float(legacy_ratio),
            "unit_probs": legacy_unit_probs or {"joint": 0.4, "chain": 0.4, "hand": 0.2},
        }
    else:
        spec = {
            "policy": name,
            "weights": resolve_policy(name, custom_weights),
            "manual_only": bool(manual_only),
            "part_matched_random": bool(part_matched_random),
        }
    return canonical_hash(spec)


# --------------------------------------------------------------------------- Legacy trajectory masks
def sample_legacy_group_mask(batch: int, ratio: float, unit_probs: dict[str, float],
                             generator: torch.Generator | None = None,
                             manual_only: bool = False) -> Tensor:
    """Boolean [B, 42] trajectory mask.

    When ``manual_only=False`` this is bit-for-bit identical to original SignRAE's
    ``sample_group_mask`` (R0 parity). When ``manual_only=True`` (R0N_TRAJ), sampling is
    restricted to the 40 manual groups and groups 40..41 (jaw, expr) remain False.
    """
    units_map = MANUAL_UNITS if manual_only else UNITS
    n_active = N_MANUAL_GROUPS if manual_only else N_GROUPS
    names = [n for n, p in unit_probs.items() if p > 0]
    if not names or any(n not in units_map for n in names):
        raise ValueError(f"unit_probs must use units from {sorted(units_map)}")
    probs = torch.tensor([float(unit_probs[n]) for n in names])
    target = max(1, min(n_active - 1, round(ratio * n_active)))
    mask = torch.zeros(batch, N_GROUPS, dtype=torch.bool)
    choice = torch.multinomial(probs / probs.sum(), batch, replacement=True, generator=generator)
    for b in range(batch):
        units = units_map[names[int(choice[b])]]
        for u in torch.randperm(len(units), generator=generator).tolist():
            mask[b, list(units[u])] = True
            if int(mask[b, :n_active].sum()) >= target:
                break
        if bool(mask[b, :n_active].all()):
            keep = units[int(torch.randint(len(units), (1,), generator=generator))]
            mask[b, list(keep)] = False
    if manual_only:
        mask[:, N_MANUAL_GROUPS:] = False
    return mask


# --------------------------------------------------------------------------- Mask v2 core
@dataclass
class MaskSample:
    hidden: np.ndarray  # [K, 40] bool, True = hidden
    requested: str
    effective: str
    fallback: bool
    span: int
    attempts: int

    def record(self, observed: np.ndarray, fps: float, patch: int, offset: int) -> dict[str, Any]:
        target = self.hidden & observed
        obs_count = max(1, int(observed.sum()))
        n = int(target.sum())
        parts = [int(target[:, p].sum()) for p in MANUAL_PART_GROUPS]
        return {
            "requested": self.requested,
            "effective": self.effective,
            "fallback": self.fallback,
            "target_slots": n,
            "ratio": n / obs_count,
            "visible_fraction": 1.0 - n / obs_count,
            "part_counts": parts,
            "body_target_fraction": parts[0] / max(1, n),
            "span_seconds": float(self.span * patch / max(fps, 1e-6)),
            "attempts": self.attempts,
            "crop_offset": int(offset),
            "mask_sha256": hashlib.sha256(
                np.asarray(target.shape, dtype="<i8").tobytes() + np.packbits(target).tobytes()
            ).hexdigest(),
        }


def length_bin(k: int, width: int = 16) -> int:
    return max(0, (int(k) - 1) // width)


def select_bank(bank: dict[str, list], k: int, width: int = 16) -> list:
    if not bank:
        return []
    q = str(length_bin(k, width))
    if q in bank and bank[q]:
        return bank[q]
    nonempty = [b for b, v in bank.items() if v]
    if not nonempty:
        return []
    nearest = min(nonempty, key=lambda b: (abs(int(b) - int(q)), int(b)))
    return bank[nearest]


def _block(k: int, start: int, span: int, joints: np.ndarray = _JOINTS) -> np.ndarray:
    m = np.zeros((k, N_MANUAL_GROUPS), dtype=bool)
    m[start : start + span, joints] = True
    return m


def _fractional_span(k: int, rng: np.random.Generator, lo: float, hi: float,
                     anchors: int = 1) -> int:
    return min(k - anchors, max(1, round(k * float(rng.uniform(lo, hi)))))


def _sample_temporal(k: int, rng: np.random.Generator, fps: float, patch: int,
                     energy: np.ndarray | None = None) -> tuple[np.ndarray, int] | None:
    lo, hi = ((0.2, 0.4), (0.5, 0.8), (0.9, 1.5))[int(rng.integers(3))]
    n = min(k - 2, int(0.6 * k), max(1, round(float(rng.uniform(lo, hi)) * fps / patch)))
    if n < 1 or k - n <= 1:
        return None
    starts = np.arange(1, k - n)
    probs = None
    if energy is not None and len(energy) >= k and rng.random() < 0.5:
        score = np.asarray(energy[starts + n // 2], dtype=np.float64).clip(0.0)
        if np.isfinite(score).all() and score.sum() > 0:
            probs = score / score.sum()
    start = int(rng.choice(starts, p=probs))
    return _block(k, start, n), n


def _sample_spatial(family: str, k: int, rng: np.random.Generator
                    ) -> tuple[np.ndarray, int, np.ndarray | None] | None:
    if family == "J":
        n = int(rng.integers(8, 13))  # 8..12 of 40 manual joints (.20-.30)
        body = 2 + int(n >= 11)
        left = (n - body) // 2
        right = n - body - left
        if rng.random() < 0.5:
            left, right = right, left
        joints = np.concatenate(
            [
                rng.choice(_JOINTS[p], count, replace=False)
                for p, count in zip(MANUAL_PART_GROUPS, (body, left, right), strict=True)
            ]
        )
        return _block(k, 0, k, joints), k, None

    side = int(rng.integers(2))
    hand = _JOINTS[MANUAL_PART_GROUPS[side + 1]]

    if family == "F":
        n_chains = int(rng.integers(1, 4))  # 1..3 distinct finger chains across both hands
        first = int(rng.integers(5)) + 5 * side
        rest = rng.choice(np.delete(np.arange(10), first), n_chains - 1, replace=False)
        joints = _CHAINS[np.r_[first, rest]].ravel()
        return _block(k, 0, k, joints), k, None

    if family in ("H", "Hs"):
        n_chains = int(rng.integers(1, 3))  # 1..2 finger chains on chosen hand
        chosen = rng.choice(5, n_chains, replace=False)
        joints = hand.reshape(5, 3)[chosen].ravel()
        if family == "Hs" or rng.random() < 0.70:
            n = _fractional_span(k, rng, 0.25, 0.60, anchors=1)
            anchor = joints
        else:
            n = k
            anchor = None
    elif family in ("C", "C_hand", "W"):
        wrist_chain = family == "W" or (family == "C" and rng.random() < 0.25)
        if wrist_chain:
            # Nested {wrist}, {elbow,wrist}, {shoulder,elbow,wrist} equiprobable.
            depth = int(rng.integers(1, 4))
            joints = np.asarray(ARM_CHAINS[side][-depth:], dtype=int)
            anchor = joints
        else:
            joints = hand
            anchor = hand
        n = _fractional_span(k, rng, 0.20, 0.50, anchors=1)
    else:
        raise ValueError(f"Unknown spatial family {family!r}")

    if n < 1 or n > k:
        return None
    start = int(rng.integers(0, k - n + 1))
    return _block(k, start, n, joints), n, anchor


def _segment_template(family: str, k: int, events: tuple[int, ...], rng: np.random.Generator,
                      fps: float, patch: int) -> tuple[int, int, list[int]] | None:
    base = family[0]
    if base == "B":
        if not events or k < 3:
            return None
        n = min(k - 2, max(1, round(float(rng.uniform(0.20, 0.60)) * fps / patch)))
        center = int(rng.choice(events)) + int(rng.integers(-1, 2))
        start = int(np.clip(center - n // 2, 1, k - n - 1))
        return start, n, list(range(n))

    edges = [0, *sorted(int(e) for e in events if 0 < int(e) < k), k]
    eligible = [(s, e) for s, e in zip(edges, edges[1:]) if e - s >= 3]
    if not eligible or not events:
        return None
    s, e = eligible[int(rng.integers(len(eligible)))]
    s = int(np.clip(s + int(rng.integers(-1, 2)), 0, k - 3))
    e = int(np.clip(e + int(rng.integers(-1, 2)), s + 3, k))
    n = e - s
    if rng.random() < 0.70:
        anchors = {0, n - 1}
        if n >= 4:
            anchors.add(n // 2)
        offsets = [i for i in range(n) if i not in anchors]
    else:
        width = _fractional_span(n, rng, 0.30, 0.60, anchors=2)
        start_rel = int(rng.integers(1, max(2, n - width)))
        offsets = list(range(start_rel, min(n - 1, start_rel + width)))
    if not offsets:
        return None
    return s, n, offsets


def _sample_event_mask(family: str, k: int, observed: np.ndarray, events: tuple[int, ...],
                       rng: np.random.Generator, fps: float, patch: int, bank: dict,
                       placement_rng: np.random.Generator,
                       bin_width: int = 16) -> tuple[np.ndarray, int, str] | None:
    base = family[0]
    template = _segment_template(family, k, events, rng, fps, patch)
    effective = family if template is not None else (base + "0")
    if template is None:
        templates = [
            (int(n), list(offsets))
            for n, offsets in select_bank(bank.get(base, {}), k, width=bin_width)
            if int(n) <= k - (2 if base == "B" else 0)
        ]
        if not templates:
            # Synthesize matched-duration template if bank is empty (e.g., before audit).
            if base == "B":
                if k < 3:
                    return None
                n = min(k - 2, max(1, round(float(rng.uniform(0.20, 0.60)) * fps / patch)))
                offsets = list(range(n))
            else:
                if k < 4:
                    return None
                n = min(k, max(3, round(float(rng.uniform(0.40, 1.00)) * fps / patch)))
                anchors = {0, n - 1} | ({n // 2} if n >= 4 else set())
                offsets = [i for i in range(n) if i not in anchors]
                if not offsets:
                    return None
        else:
            n, offsets = templates[int(rng.integers(len(templates)))]
        start = -1
    else:
        start, n, offsets = template

    if effective.endswith("0"):
        edge = int(base == "B")
        starts = np.arange(edge, k - n + 1 - edge)
        if len(starts) == 0:
            return None
        off_arr = np.asarray(offsets, dtype=int)
        if start >= 0:
            orig_counts = observed[start + off_arr].sum(0)
            starts = np.array(
                [i for i in starts if np.array_equal(observed[i + off_arr].sum(0), orig_counts)],
                dtype=int,
            )
        others = starts[starts != start]
        if len(others):
            start = int(placement_rng.choice(others))
        elif len(starts):
            start = int(placement_rng.choice(starts))
        else:
            return None

    hidden = np.zeros((k, N_MANUAL_GROUPS), dtype=bool)
    hidden[start + np.asarray(offsets, dtype=int)] = True
    return hidden, n, effective


def random_mask(observed: np.ndarray, rng: np.random.Generator, ratio: float,
                matched_parts: list[int] | None = None) -> np.ndarray:
    """Select random joint-time slots respecting the 20% visible floor."""
    obs_total = int(observed.sum())
    limit = int(np.floor(0.80 * obs_total))
    if limit < 2:
        raise ValueError("Too few observed slots for a legal random mask")
    n = min(limit, max(2, round(obs_total * float(ratio))))
    if matched_parts is not None and 2 <= sum(matched_parts) <= limit:
        m = np.zeros_like(observed, dtype=bool)
        for part, count in zip(MANUAL_PART_GROUPS, matched_parts, strict=True):
            if count <= 0:
                continue
            region = np.zeros_like(observed, dtype=bool)
            region[:, part] = observed[:, part]
            slots = np.flatnonzero(region)
            if len(slots):
                m.flat[rng.choice(slots, min(int(count), len(slots)), replace=False)] = True
        if int(m.sum()) >= 2:
            return m
    slots = np.flatnonzero(observed)
    m = np.zeros_like(observed, dtype=bool)
    m.flat[rng.choice(slots, n, replace=False)] = True
    return m


def is_legal_mask(hidden: np.ndarray, observed: np.ndarray, family: str,
                  anchor: np.ndarray | None = None) -> bool:
    """Enforce all policy contract invariants from 04 §2."""
    targets = hidden & observed
    context = (~hidden) & observed
    if int(targets.sum()) < 2:
        return False
    if int(context.sum()) < max(1, int(np.ceil(0.20 * int(observed.sum())))):
        return False
    if anchor is not None and not context[:, anchor].any():
        return False
    if family in ("T", "E(T)", "B", "B0", "S", "S0"):
        where = np.flatnonzero(targets.any(-1))
        if len(where) == 0:
            return False
        if not (context[: where[0]].any() and context[where[-1] + 1 :].any()):
            return False
    return True


def sample_v2_mask(observed: np.ndarray, weights: dict[str, float], *, key: tuple[Any, ...],
                   fps: float, patch: int = 1, events: tuple[int, ...] = (),
                   energy: np.ndarray | None = None, bank: dict | None = None,
                   part_matched: bool = False) -> MaskSample:
    """Draw one v2 mask for a clip with paired RNG streams and deterministic fallback."""
    observed = np.asarray(observed, dtype=bool)
    if observed.ndim != 2 or observed.shape[1] != N_MANUAL_GROUPS:
        raise ValueError(f"observed must have shape [K, {N_MANUAL_GROUPS}], got {observed.shape}")
    k = len(observed)
    bank = bank or {}
    bin_width = int(bank.get("bin_width", 16 * max(1, 2 // max(1, patch))))
    family_rng = rng_for(*key, "family")
    names = list(weights)
    probs = np.asarray(list(weights.values()), dtype=np.float64)
    probs = probs / probs.sum()
    family = str(family_rng.choice(names, p=probs))
    paired = {"S0": "S", "B0": "B", "E(T)": "T"}.get(family, family)
    r_bank = select_bank(bank.get("R", {}), k, width=bin_width)

    last_hidden: np.ndarray | None = None
    for attempt in range(10):
        draw = rng_for(*key, paired, attempt)
        anchor: np.ndarray | None = None
        effective = family
        if family in ("S", "B", "S0", "B0"):
            proposal = _sample_event_mask(
                family, k, observed, events, draw, fps, patch, bank,
                rng_for(*key, family, "placement", attempt), bin_width=bin_width,
            )
            if proposal is None:
                continue
            hidden, span, effective = proposal
        elif family in ("T", "E(T)"):
            proposal = _sample_temporal(k, draw, fps, patch, energy if family == "E(T)" else None)
            if proposal is None:
                continue
            hidden, span = proposal
        elif family == "R":
            if r_bank:
                entry = r_bank[int(draw.integers(len(r_bank)))]
                ratio = float(entry[0])
                parts = [int(x) for x in entry[1:4]] if (part_matched and len(entry) >= 4) else None
            else:
                ratio, parts = 0.12, None
            hidden, span = random_mask(observed, draw, ratio, parts), 0
        else:
            proposal = _sample_spatial(family, k, draw)
            if proposal is None:
                continue
            hidden, span, anchor = proposal

        last_hidden = hidden
        if is_legal_mask(hidden, observed, effective, anchor):
            return MaskSample(hidden, family, effective, effective != family, span, attempt + 1)

    # Deterministic matched random fallback after 10 resamples.
    if last_hidden is not None:
        targets = observed & last_hidden
        ratio = float(targets.sum() / max(1, int(observed.sum())))
        parts = [int(targets[:, p].sum()) for p in MANUAL_PART_GROUPS]
    else:
        ratio, parts = 0.12, None
    hidden = random_mask(observed, rng_for(*key, paired, "fallback"), ratio, parts)
    if not is_legal_mask(hidden, observed, "R"):
        raise ValueError(f"No legal mask possible for clip key={key!r} with shape {observed.shape}")
    return MaskSample(hidden, family, "R", True, 0, 10)


class MaskPolicy:
    """Unified mask policy wrapper producing [B, T, 42] boolean group-time masks + metadata."""

    def __init__(self, policy_name: str, *, custom_weights: dict[str, float] | None = None,
                 manual_only: bool = True, patch: int = 1, part_matched_random: bool = False,
                 legacy_ratio: float = 0.3,
                 legacy_unit_probs: dict[str, float] | None = None,
                 bank: dict | None = None):
        self.policy_name = policy_name
        self.manual_only = False if policy_name == "R0_TRAJ" else bool(manual_only)
        if policy_name == "R0N_TRAJ":
            self.manual_only = True
        self.patch = int(patch)
        self.part_matched_random = bool(part_matched_random)
        self.legacy_ratio = float(legacy_ratio)
        self.legacy_unit_probs = dict(
            legacy_unit_probs or {"joint": 0.4, "chain": 0.4, "hand": 0.2}
        )
        self.bank = bank or {}
        self.is_legacy = policy_name in LEGACY_POLICIES
        self.weights = None if self.is_legacy else resolve_policy(policy_name, custom_weights)
        self.sha256 = policy_sha256(
            policy_name,
            custom_weights=custom_weights,
            manual_only=self.manual_only,
            part_matched_random=self.part_matched_random,
            legacy_ratio=self.legacy_ratio,
            legacy_unit_probs=self.legacy_unit_probs,
        )

    def sample_batch(self, lengths: Tensor, *, seed: int, draw_index: int = 0,
                     meta: list[dict[str, Any]] | None = None,
                     legacy_generator: torch.Generator | None = None,
                     max_len: int | None = None) -> tuple[Tensor, list[dict[str, Any]]]:
        """Sample group-time boolean mask [B, T, 42] (True = hidden) and per-clip audit records."""
        b = len(lengths)
        t_max = int(max_len if max_len is not None else int(lengths.max().item()))

        if self.is_legacy:
            if legacy_generator is None:
                legacy_generator = torch.Generator().manual_seed(int(seed + draw_index))
            gm2d = sample_legacy_group_mask(
                b, self.legacy_ratio, self.legacy_unit_probs,
                generator=legacy_generator, manual_only=self.manual_only,
            )
            gm = gm2d[:, None, :].expand(b, t_max, N_GROUPS).clone()
            records = []
            for i in range(b):
                L = int(lengths[i].item())
                gm[i, L:, :] = False
                n_active = N_MANUAL_GROUPS if self.manual_only else N_GROUPS
                target = gm[i, :L, :N_MANUAL_GROUPS].numpy()
                parts = [int(target[:, p].sum()) for p in MANUAL_PART_GROUPS]
                n_t = int(target.sum())
                records.append(
                    {
                        "requested": self.policy_name,
                        "effective": self.policy_name,
                        "fallback": False,
                        "target_slots": n_t,
                        "ratio": float(gm2d[i, :n_active].float().mean().item()),
                        "visible_fraction": float(1.0 - gm2d[i, :n_active].float().mean().item()),
                        "part_counts": parts,
                        "body_target_fraction": parts[0] / max(1, n_t),
                        "span_seconds": float(L / 25.0),
                        "attempts": 1,
                        "crop_offset": int((meta[i] or {}).get("crop_offset", 0)) if meta else 0,
                    }
                )
            return gm, records

        assert self.weights is not None
        gm = torch.zeros((b, t_max, N_GROUPS), dtype=torch.bool)
        records = []
        for i in range(b):
            L = int(lengths[i].item())
            item_meta = (meta[i] if meta and i < len(meta) else None) or {}
            clip_id = item_meta.get("clip_key") or item_meta.get("sample_id") or f"idx_{i}"
            offset = int(item_meta.get("crop_offset", 0))
            fps = float(item_meta.get("effective_fps", 25.0))
            is_resampled = bool(item_meta.get("is_resampled_by_crop", False))
            events = () if is_resampled else tuple(item_meta.get("events", ()))
            energy = None if is_resampled else item_meta.get("energy")

            if self.patch > 1:
                k = (L + self.patch - 1) // self.patch
                events = tuple(sorted({int(e) // self.patch for e in events if 0 < int(e) < L}))
                if energy is not None and len(energy) >= L:
                    energy_arr = np.asarray(energy[:L], dtype=np.float32)
                    energy = np.maximum.reduceat(energy_arr, np.arange(0, L, self.patch))
            else:
                k = L

            observed = np.ones((k, N_MANUAL_GROUPS), dtype=bool)
            key = (int(seed), int(draw_index), str(clip_id), offset)
            sample = sample_v2_mask(
                observed,
                self.weights,
                key=key,
                fps=fps,
                patch=self.patch,
                events=events,
                energy=energy,
                bank=self.bank,
                part_matched=self.part_matched_random,
            )
            if self.patch > 1:
                expanded = np.repeat(sample.hidden, self.patch, axis=0)[:L]
            else:
                expanded = sample.hidden
            gm[i, :L, :N_MANUAL_GROUPS] = torch.from_numpy(expanded)
            records.append(sample.record(observed, fps, self.patch, offset))
        return gm, records


# --------------------------------------------------------------------------- Motion events & audit
def motion_energy_and_events(raw_pose: np.ndarray, source_indices: np.ndarray,
                             source_fps: float, patch: int = 1,
                             threshold: float | None = None,
                             wrist_positions: np.ndarray | None = None
                             ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
    """Compute robust per-clip saliency & train-calibrated motion-event landmarks on native time.

    Uses angular speed of the 30 finger joints (axis-angle differences over physical dt)
    combined with wrist/arm speed (FK wrist positions if provided, else arm angular speed),
    each normalized by its clip 95th percentile and smoothed with [0.25, 0.50, 0.25].
    """
    t = len(raw_pose)
    n_patches = (t + patch - 1) // patch
    if t < 4 or len(source_indices) != t:
        return (), np.zeros(n_patches, dtype=np.float32), np.zeros(0, dtype=np.float32)
    dt = np.diff(np.asarray(source_indices, dtype=np.float64)) / max(float(source_fps), 1e-6)
    if len(dt) < 2 or np.any(dt <= 0):
        return (), np.zeros(n_patches, dtype=np.float32), np.zeros(0, dtype=np.float32)

    def _scaled_rate(delta: np.ndarray) -> np.ndarray:
        speed = np.linalg.norm(delta, axis=-1).mean(axis=-1) / dt
        scale = float(np.quantile(speed, 0.95))
        return np.clip(speed / max(scale, 1e-8), 0.0, 1.0)

    fingers = raw_pose[:, 30:120].reshape(t, 30, 3)
    finger_rate = _scaled_rate(np.diff(fingers, axis=0))
    if wrist_positions is not None and len(wrist_positions) == t:
        wrist_rate = _scaled_rate(np.diff(wrist_positions, axis=0))
    else:
        arms = raw_pose[:, [3 * j + c for j in (*ARM_CHAINS[0], *ARM_CHAINS[1]) for c in range(3)]]
        arms = arms.reshape(t, 6, 3)
        wrist_rate = _scaled_rate(np.diff(arms, axis=0))

    energy = 0.5 * (finger_rate + wrist_rate)
    smooth = np.convolve(np.pad(energy, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
    frame_energy = np.r_[smooth[0], smooth].astype(np.float32)
    patch_energy = (
        np.maximum.reduceat(frame_energy, np.arange(0, t, patch))
        if patch > 1
        else frame_energy
    )

    events: list[int] = []
    min_gap = max(3, round(0.24 * source_fps / patch))
    if threshold is not None and float(np.ptp(smooth)) > 1e-6:
        cands = (
            np.flatnonzero(
                (smooth[1:-1] <= smooth[:-2])
                & (smooth[1:-1] < smooth[2:])
                & (smooth[1:-1] <= float(threshold))
            )
            + 2
        )
        for frame in sorted(cands.tolist(), key=lambda idx: float(frame_energy[idx])):
            pos = frame // patch
            if min_gap <= pos <= len(patch_energy) - min_gap and all(
                abs(pos - prev) >= min_gap for prev in events
            ):
                events.append(int(pos))
    return tuple(sorted(events)), patch_energy.astype(np.float32), smooth.astype(np.float32)


def calibrate_motion_and_mask_bank(train_split, indices: list[int], *, patch: int = 1,
                                   seed: int = 17, draws: int = 8,
                                   quantile: float = 0.25) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train-only calibration of motion-event threshold, S/B templates, and C0 R-histogram.

    Returns ``(bank, audit_summary)`` where ``bank`` is passed to ``PoseDataset`` & ``MaskPolicy``
    and ``audit_summary`` is the full Phase 0 mask simulator report (05 §5).
    """
    bin_width = 16 if patch > 1 else 32
    smoothed_all: list[np.ndarray] = []
    clip_cache: list[dict[str, Any]] = []
    resampled_count = 0

    for idx in indices:
        raw, meta = train_split.raw_pose(idx)
        item = train_split.inputs[idx]
        clip_key = f"{meta['corpus']}/{meta['sample_id']}"
        is_resampled = bool(meta.get("is_resampled_by_crop", False))
        if is_resampled:
            resampled_count += 1
        _, _, smooth = motion_energy_and_events(
            raw, meta["source_indices"], meta["source_fps"], patch=patch, threshold=None
        )
        if len(smooth):
            smoothed_all.append(smooth)
        clip_cache.append({"raw": raw, "meta": meta, "clip_key": clip_key, "item": item})

    threshold = (
        float(np.quantile(np.concatenate(smoothed_all), quantile)) if smoothed_all else 0.25
    )

    clips_motion: dict[str, dict[str, Any]] = {}
    s_templates: dict[str, list] = defaultdict(list)
    b_templates: dict[str, list] = defaultdict(list)
    r_hist: dict[str, list] = defaultdict(list)

    # First pass: compute train-calibrated events, energy, and S/B template banks.
    for entry in clip_cache:
        meta = entry["meta"]
        raw = entry["raw"]
        events, energy, _ = motion_energy_and_events(
            raw, meta["source_indices"], meta["source_fps"], patch=patch, threshold=threshold
        )
        clips_motion[entry["clip_key"]] = {
            "events": list(events),
            "frame_energy": energy.tolist(),
            "effective_fps": float(meta["effective_fps"]),
            "is_resampled_by_crop": bool(meta.get("is_resampled_by_crop", False)),
        }
        k = (len(raw) + patch - 1) // patch
        bkey = str(length_bin(k, bin_width))
        if events and not meta.get("is_resampled_by_crop", False):
            for d in range(draws):
                rng = rng_for(seed, "template", entry["clip_key"], d)
                ts = _segment_template("S", k, events, rng, meta["effective_fps"], patch)
                if ts is not None:
                    s_templates[bkey].append([int(ts[1]), list(ts[2])])
                tb = _segment_template("B", k, events, rng, meta["effective_fps"], patch)
                if tb is not None:
                    b_templates[bkey].append([int(tb[1]), list(tb[2])])

    bank: dict[str, Any] = {
        "patch": int(patch),
        "bin_width": int(bin_width),
        "event_threshold": threshold,
        "event_quantile": float(quantile),
        "segmentation_label": "motion_event_heuristic",
        "random_audit_part_matched": True,
        "S": dict(s_templates),
        "B": dict(b_templates),
        "R": {},
        "clips": clips_motion,
    }

    # Build C0 length-binned target histogram for R / Rmatch (train-only!).
    c0_weights = resolve_policy("C0")
    for entry in clip_cache:
        meta = entry["meta"]
        k = (len(entry["raw"]) + patch - 1) // patch
        bkey = str(length_bin(k, bin_width))
        observed = np.ones((k, N_MANUAL_GROUPS), dtype=bool)
        cm = clips_motion[entry["clip_key"]]
        events = () if cm["is_resampled_by_crop"] else tuple(cm["events"])
        energy = None if cm["is_resampled_by_crop"] else np.asarray(cm["frame_energy"])
        for d in range(draws):
            sample = sample_v2_mask(
                observed, c0_weights, key=(seed, "c0_hist", entry["clip_key"], d),
                fps=meta["effective_fps"], patch=patch, events=events, energy=energy, bank=bank,
            )
            if sample.requested != "R":
                rec = sample.record(observed, meta["effective_fps"], patch, 0)
                r_hist[bkey].append([rec["ratio"], *rec["part_counts"]])
    bank["R"] = dict(r_hist)

    # Full Phase 0 family simulator audit across all 13 families.
    per_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    finger_hits = np.zeros(10, dtype=np.int64)
    side_hits = np.zeros(2, dtype=np.int64)

    for fam in FAMILIES:
        fam_w = {fam: 100.0}
        for entry in clip_cache:
            meta = entry["meta"]
            k = (len(entry["raw"]) + patch - 1) // patch
            observed = np.ones((k, N_MANUAL_GROUPS), dtype=bool)
            cm = clips_motion[entry["clip_key"]]
            events = () if cm["is_resampled_by_crop"] else tuple(cm["events"])
            energy = None if cm["is_resampled_by_crop"] else np.asarray(cm["frame_energy"])
            for d in range(draws):
                sample = sample_v2_mask(
                    observed, fam_w, key=(seed, "audit", fam, entry["clip_key"], d),
                    fps=meta["effective_fps"], patch=patch, events=events, energy=energy, bank=bank,
                    part_matched=(fam == "R"),
                )
                rec = sample.record(observed, meta["effective_fps"], patch, 0)
                per_family[fam].append(rec)
                if fam in ("H", "Hs", "F"):
                    for f_idx, chain in enumerate(_CHAINS):
                        if sample.hidden[:, chain].any():
                            finger_hits[f_idx] += 1
                    if sample.hidden[:, 10:25].any():
                        side_hits[0] += 1
                    if sample.hidden[:, 25:40].any():
                        side_hits[1] += 1

    family_summary = {}
    for fam, rows in per_family.items():
        parts = np.array([r["part_counts"] for r in rows], dtype=np.int64)
        total_slots = parts.sum(axis=0)
        grand = max(1, int(total_slots.sum()))
        family_summary[fam] = {
            "count": len(rows),
            "mean_ratio": float(np.mean([r["ratio"] for r in rows])),
            "mean_target_slots": float(np.mean([r["target_slots"] for r in rows])),
            "min_visible_fraction": float(np.min([r["visible_fraction"] for r in rows])),
            "mean_span_seconds": float(np.mean([r["span_seconds"] for r in rows])),
            "fallback_fraction": float(np.mean([r["fallback"] for r in rows])),
            "body_share": float(total_slots[0] / grand),
            "lhand_share": float(total_slots[1] / grand),
            "rhand_share": float(total_slots[2] / grand),
            "part_totals": total_slots.tolist(),
        }

    # Policy-level expected exposure summary across main candidates.
    policy_summary = {}
    for cname in ("J-only", "R-only", "C0", "C1", "C4", "C5", "C6", "C7", "C8"):
        w = resolve_policy(cname)
        ratio = sum((p / 100.0) * family_summary[f]["mean_ratio"] for f, p in w.items())
        body_s = sum((p / 100.0) * family_summary[f]["body_share"] for f, p in w.items())
        fb = sum((p / 100.0) * family_summary[f]["fallback_fraction"] for f, p in w.items())
        policy_summary[cname] = {
            "expected_mean_ratio": float(ratio),
            "expected_body_share": float(body_s),
            "expected_fallback_fraction": float(fb),
            "low_body_share_warning": bool(body_s < 0.10),
        }

    audit = {
        "n_clips": len(indices),
        "draws_per_family": draws,
        "patch": patch,
        "event_threshold": threshold,
        "segmentation_label": "motion_event_heuristic",
        "random_audit_part_matched": True,
        "resampled_by_crop_fraction": float(resampled_count / max(1, len(indices))),
        "eligible_event_clip_fraction": float(
            np.mean([len(v["events"]) > 0 for v in clips_motion.values()])
        ),
        "finger_chain_hits": finger_hits.tolist(),
        "hand_side_hits": {"left": int(side_hits[0]), "right": int(side_hits[1])},
        "families": family_summary,
        "policies": policy_summary,
        "bank_sha256": canonical_hash(
            {k: bank[k] for k in ("patch", "bin_width", "event_threshold", "S", "B", "R")}
        ),
    }
    return bank, audit


def save_mask_bank(bank: dict[str, Any], path) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(bank), encoding="utf-8")


def load_mask_bank(path) -> dict[str, Any]:
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))
