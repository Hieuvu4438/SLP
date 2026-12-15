"""Mask primitives, equal-mixture candidates and per-example sampling (protocol 07 §3, §5.1).

The five core primitives are J, H, C_h, W and T; R is the nonsemantic baseline.  J, H, W, T
and R reuse the locked v2 geometry and RNG streams unchanged (``v2.masks.sample`` with a
single-family policy).  C_h is the deliberate refinement of 07 §3: hand-only CAM, all 15
local finger rotations of one side over a .20-.50 crop span, wrist kept in the body, and a
visible hand anchor before *and* after the gap whenever the crop allows it.  The legacy v2
``C`` (75% hand / 25% W) is not a core primitive.

One family is drawn per example (categorical), never a union of masks.  Every draw records
the requested and effective family; a draw that cannot be made legal in 10 attempts falls
back to a severity-matched legal random mask (v2 rule) and is flagged.
"""

import hashlib
import itertools
import json
from dataclasses import dataclass

import numpy as np

from ..pose import PARTS
from ..v2_controlled_native25 import masks as v2masks
from ..v2_controlled_native25.masks import JOINTS, Mask, block, fractional_span, legal, random_mask, rng_for

CORE = ("J", "H", "C_h", "W", "T")
BASELINE = "R"
# Delegated to the frozen v2 implementation without any change of geometry or RNG keys.
V2_DELEGATED = ("J", "H", "W", "T", "R", "Hs", "F")
EXTENSIONS = ("Cs", "Uj", "Mj", "KA", "KB", "K0A", "K0B", "G0", "Gnear")
# Rm = Rmatch(S): random slots with exactly the realized per-part target counts of a source
# group's draw on the same clip (07 §5.3).  It preserves ratio and part marginals, not structure.
CONTROLS = ("Rm",)
CLEAN = "clean"  # Method A clean branch (no mask); a measurement family, never sampled
ORDER = (*CORE, BASELINE, "Hs", "F", *EXTENSIONS, *CONTROLS, CLEAN)
# Temporal families must keep context on both sides of the hidden span (v2 ``legal`` rule).
TEMPORAL = {"T", "KA", "KB", "K0A", "K0B", "G0", "Gnear"}


@dataclass
class Draw(Mask):
    """v2 ``Mask`` plus a free-text note (e.g. a one-sided C_h anchor)."""

    note: str = ""


def canonical(families):
    """Sort family names in the fixed protocol order (J, H, C_h, W, T, R, ...)."""
    unknown = set(families).difference(ORDER)
    if unknown:
        raise ValueError(f"Unknown mask families {sorted(unknown)}")
    if len(set(families)) != len(tuple(families)):
        raise ValueError("Duplicated family in a candidate")
    return tuple(sorted(families, key=ORDER.index))


def equal_mixture(families):
    """Equal conditional sampling probabilities, in percent, with no background R5."""
    families = canonical(families)
    return {f: 100 / len(families) for f in families}


def candidate_id(families):
    """Deterministic ID from sorted family names: ``J-only``, ``J-T``, ``H-C_h-T`` ..."""
    families = canonical(families)
    return f"{families[0]}-only" if len(families) == 1 else "-".join(families)


def families_of(name):
    """Inverse of ``candidate_id`` for core subsets and singles."""
    if name == "REF5":
        return CORE
    if name.endswith("-only"):
        return canonical((name[:-5],))
    # Family names never contain "-" (C_h uses an underscore), so the split is unambiguous.
    return canonical(name.split("-"))


def weights_hash(weights):
    text = json.dumps({k: round(float(v), 12) for k, v in sorted(weights.items())},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def validate_weights(weights):
    if (not weights or any(f not in ORDER or f == CLEAN for f in weights)
            or any(type(x) not in (int, float) or not np.isfinite(x) or x <= 0
                   for x in weights.values()) or not np.isclose(sum(weights.values()), 100)):
        raise ValueError(f"A policy must allocate 100% across known families: {weights}")
    return {f: float(weights[f]) for f in canonical(weights)}


def core_subsets(sizes=(1, 2, 3, 4), primitives=CORE):
    """All C(5,1)+C(5,2)+C(5,3)+C(5,4) = 30 subsets of the five primitives (07 §5.1)."""
    rows = []
    for size in sizes:
        rows.extend(canonical(c) for c in itertools.combinations(primitives, size))
    return rows


def registry(extra=None):
    """Named candidate -> conditional weights (percent).  Core IDs plus REF5 and R-only."""
    table = {"REF5": equal_mixture(CORE), "R-only": {"R": 100.0}}
    for subset in core_subsets():
        table[candidate_id(subset)] = equal_mixture(subset)
    for name, weights in (extra or {}).items():
        if name in table and table[name] != validate_weights(weights):
            raise ValueError(f"Custom policy {name} redefines a core candidate")
        table[name] = validate_weights(weights)
    return table


def hand_context(k, rng):
    """C_h geometry: one side's 15 finger rotations, .20-.50 crop, gap inside the crop."""
    side = int(rng.integers(2))
    hand = JOINTS[PARTS[side + 1]]
    n = fractional_span(k, rng, .20, .50)
    if n < 1:
        return None
    # Keep at least one patch of the target hand before and after the gap when feasible.
    start = int(rng.integers(1, k - n)) if k - n >= 2 else int(rng.integers(k - n + 1))
    return block(k, start, n, hand), n, hand


def both_sides_visible(hidden, observed, joints):
    """True when the target joints keep visible context before and after the hidden span."""
    context = (~hidden & observed)[:, joints].any(-1)
    rows = np.flatnonzero((hidden & observed)[:, joints].any(-1))
    return bool(len(rows)) and context[:rows[0]].any() and context[rows[-1] + 1:].any()


def _fallback(observed, last_hidden, key, family):
    """v2 rule: legal random mask matching the last attempted severity and part counts."""
    targets = observed & last_hidden if last_hidden is not None else None
    ratio = float(targets.sum() / max(1, observed.sum())) if targets is not None else .10
    counts = [int(targets[:, p].sum()) for p in PARTS] if targets is not None else None
    hidden = random_mask(observed, rng_for(*key, family, "fallback"), ratio, counts)
    if not legal(hidden, observed, "R"):
        raise ValueError(f"No legal mask for {key}")
    return Draw(hidden, family, "R", True, 0, 10)


def sample_family(observed, family, *, key, fps, patch, bank=None, sidecar=None,
                  part_matched=False, extensions=None):
    """Draw one mask of ``family`` on an observed patch grid ``[K, 40]``."""
    if family in V2_DELEGATED:
        m = v2masks.sample(observed, {family: 100}, key=key, fps=fps, patch=patch,
                           bank=bank or {}, part_matched=part_matched)
        return Draw(m.hidden, m.requested, m.effective, m.fallback, m.span, m.attempts)
    if family == "Rm":
        return rmatch(observed, key=key, fps=fps, patch=patch, bank=bank, sidecar=sidecar,
                      extensions=extensions or {})
    if family in EXTENSIONS:
        from . import extensions as ext
        return ext.sample(observed, family, key=key, fps=fps, patch=patch, sidecar=sidecar,
                          options=extensions or {})
    if family != "C_h":
        raise ValueError(f"Unknown family {family}")
    k = len(observed)
    last_hidden = one_sided = None
    for attempt in range(10):
        proposal = hand_context(k, rng_for(*key, family, attempt))
        if proposal is None:
            continue
        hidden, span, hand = proposal
        last_hidden = hidden
        if not legal(hidden, observed, family, hand):
            continue
        if k - span < 2 or both_sides_visible(hidden, observed, hand):
            return Draw(hidden, family, family, False, span, attempt + 1)
        if one_sided is None:
            one_sided = Draw(hidden, family, family, False, span, attempt + 1,
                             note="one-sided hand anchor (missing-data clip)")
    if one_sided is not None:
        return one_sided
    return _fallback(observed, last_hidden, key, family)


def rmatch(observed, *, key, fps, patch, bank, sidecar, extensions):
    """Random mask with the per-part counts of the source group's draw for this clip/key."""
    source = extensions.get("rmatch_source")
    if not source:
        raise ValueError("Rm needs extensions['rmatch_source'] = source group weights")
    reference = sample_policy(observed, source, key=key, fps=fps, patch=patch, bank=bank,
                              sidecar=sidecar, extensions=extensions)
    target = reference.hidden & observed
    counts = [int(target[:, p].sum()) for p in PARTS]
    ratio = float(target.sum() / max(1, observed.sum()))
    hidden = random_mask(observed, rng_for(*key, "Rm"), ratio, counts)
    if not legal(hidden, observed, "R"):
        return _fallback(observed, hidden, key, "Rm")
    return Draw(hidden, "Rm", "Rm", False, 0, 1, note=f"source={reference.requested}")


def sample_policy(observed, weights, *, key, fps, patch, bank=None, sidecar=None,
                  part_matched=False, extensions=None):
    """Categorical family per example (same RNG stream name as v2), then its geometry."""
    choice = rng_for(*key, "family")
    names = list(weights)
    family = str(choice.choice(names, p=np.asarray([weights[f] for f in names]) / 100))
    return sample_family(observed, family, key=key, fps=fps, patch=patch, bank=bank,
                         sidecar=sidecar, part_matched=part_matched or weights == {"R": 100.0},
                         extensions=extensions)
