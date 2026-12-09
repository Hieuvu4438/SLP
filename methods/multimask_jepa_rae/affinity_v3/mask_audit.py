"""No-training mask-library audit (protocol 07 §3.3).

Every family is drawn on the *same* clip, crop and draw index (paired keys), so the comparison
holds geometry fixed where legal.  Reports realized target ratios (global and per part), target
geometry, whole-trajectory fraction, temporal gap histograms, fallback/eligibility, target
motion energy and local interpolation stencils.  Distribution overlap uses Jensen-Shannon
divergence of per-part x span x joint-count histograms and Jaccard of matched draws, next to
an independent-draw Jaccard baseline of the same family (random-draw Jaccard alone is not a
redundancy measure).  No threshold here establishes redundant knowledge; the audit only flags
identical laws (merge without training) and reports everything else.
"""

import itertools
from collections import Counter, defaultdict

import numpy as np

from ..pose import PARTS
from .affinity import jsonable

SPAN_BINS = (0., .2, .4, .8, 1.5, 3., np.inf)          # seconds
JOINT_BINS = (1, 2, 3, 4, 7, 13, 21, 41)                # [1], [2], [3], [4-6], ... [21-40]
PART_NAMES = ("body", "left", "right")


def runs(mask_1d):
    """Lengths of contiguous True runs."""
    padded = np.r_[False, mask_1d, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return (edges[1::2] - edges[::2]).tolist()


def record(draw, observed, *, fps, patch, energy=None):
    """Geometry statistics of one realized mask on an observed patch grid ``[K, 40]``."""
    target = draw.hidden & observed
    context = ~draw.hidden & observed
    n = int(target.sum())
    joints = np.flatnonzero(target.any(0))
    gaps = [r * patch / fps for j in joints for r in runs(target[:, j])]
    whole = [bool(target[:, j].sum() == observed[:, j].sum()) for j in joints]
    neighbor = np.zeros_like(target)
    neighbor[1:] |= context[:-1]
    neighbor[:-1] |= context[1:]
    row = {
        "requested": draw.requested, "effective": draw.effective, "fallback": bool(draw.fallback),
        "eligible": not draw.fallback, "attempts": int(draw.attempts), "note": getattr(draw, "note", ""),
        "target_slots": n, "observed_slots": int(observed.sum()),
        "ratio": n / max(1, int(observed.sum())),
        **{f"{name}_slots": int(target[:, p].sum()) for name, p in zip(PART_NAMES, PARTS)},
        **{f"{name}_ratio": float(target[:, p].sum() / max(1, observed[:, p].sum()))
           for name, p in zip(PART_NAMES, PARTS)},
        "joint_count": int(len(joints)),
        "whole_trajectory_fraction": float(np.mean(whole)) if whole else np.nan,
        "max_span_seconds": max(gaps) if gaps else 0.,
        "mean_gap_seconds": float(np.mean(gaps)) if gaps else 0.,
        "stencil_fraction": float((target & neighbor).sum() / n) if n else np.nan,
    }
    if energy is not None and n:
        e = np.asarray(energy, dtype=float)[:len(target)]
        weights = target.sum(-1)
        clip = float(np.nanmean(e[observed.any(-1)])) if observed.any() else np.nan
        tgt = float(np.nansum(e * weights) / weights.sum())
        row |= {"target_energy": tgt, "clip_energy": clip,
                "energy_ratio": tgt / clip if clip and np.isfinite(clip) and clip > 0 else np.nan}
    row["hist_key"] = histogram_key(row)
    return row, target


def histogram_key(row):
    parts = "".join("1" if row[f"{p}_slots"] else "0" for p in PART_NAMES)
    span = int(np.digitize(row["max_span_seconds"], SPAN_BINS[1:-1]))
    joints = int(np.digitize(row["joint_count"], JOINT_BINS[1:-1]))
    return f"{parts}|s{span}|j{joints}"


def jensen_shannon(p, q):
    """Base-2 JSD in [0, 1] between two count dictionaries."""
    keys = sorted(set(p) | set(q))
    a = np.array([p.get(k, 0) for k in keys], dtype=float)
    b = np.array([q.get(k, 0) for k in keys], dtype=float)
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2

    def kl(x, y):
        keep = x > 0
        return float((x[keep] * np.log2(x[keep] / y[keep])).sum())

    return .5 * kl(a, m) + .5 * kl(b, m)


def jaccard(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else np.nan


def audit(examples, families, sample):
    """Draw every family on every paired example; ``sample(example, family, key)`` -> Draw."""
    records = []
    matched = defaultdict(list)
    independent = defaultdict(list)
    all_eligible = []
    for ex in examples:
        targets, eligible = {}, {}
        for family in families:
            key = (*ex["key"], "paired")
            draw = sample(ex, family, key)
            row, target = record(draw, ex["observed"], fps=ex["fps"], patch=ex["patch"],
                                 energy=ex.get("energy"))
            records.append({"id": ex["id"], "src": ex.get("src"), "draw": ex["draw"],
                            "crop_offset": ex.get("crop_offset"), "family": family} | row)
            targets[family], eligible[family] = target, row["eligible"]
            twin = sample(ex, family, (*ex["key"], "independent"))
            if row["eligible"] and not twin.fallback:
                independent[family].append(jaccard(target, twin.hidden & ex["observed"]))
        for a, b in itertools.combinations(families, 2):
            if eligible[a] and eligible[b]:
                matched[(a, b)].append(jaccard(targets[a], targets[b]))
        all_eligible.append(all(eligible.values()))
    return records, summarize(records, families, matched, independent, all_eligible)


def summarize(records, families, matched, independent, all_eligible):
    by_family = defaultdict(list)
    for r in records:
        by_family[r["family"]].append(r)
    families_summary = {}
    histograms = {}
    for family in families:
        rows = by_family[family]
        good = [r for r in rows if r["eligible"]]
        histograms[family] = Counter(r["hist_key"] for r in good)

        def mean(key, rows=good):
            values = [r[key] for r in rows if key in r and r[key] is not None
                      and np.isfinite(r[key])]
            return float(np.mean(values)) if values else np.nan

        gaps = [r["max_span_seconds"] for r in good]
        families_summary[family] = {
            "draws": len(rows), "fallback_fraction": float(np.mean([r["fallback"] for r in rows]))
            if rows else np.nan,
            "one_sided_anchor_fraction": float(np.mean(["one-sided" in str(r["note"])
                                                        for r in rows]))
            if rows else np.nan,
            "mean_ratio": mean("ratio"), "mean_ratio_intention_to_treat": mean("ratio", rows),
            **{f"mean_{p}_ratio": mean(f"{p}_ratio") for p in PART_NAMES},
            "part_slot_share": {p: float(np.sum([r[f"{p}_slots"] for r in good])
                                         / max(1, np.sum([r["target_slots"] for r in good])))
                                for p in PART_NAMES},
            "mean_joint_count": mean("joint_count"),
            "whole_trajectory_fraction": mean("whole_trajectory_fraction"),
            "span_seconds_quantiles": np.quantile(gaps, [.1, .5, .9]).tolist() if gaps else None,
            "gap_histogram": np.histogram(gaps, bins=SPAN_BINS)[0].tolist() if gaps else None,
            "stencil_fraction": mean("stencil_fraction"),
            "energy_ratio": mean("energy_ratio"),
            "independent_draw_jaccard": float(np.nanmean(independent[family]))
            if independent[family] else np.nan,
        }
    overlap = {}
    for a, b in itertools.combinations(families, 2):
        values = matched[(a, b)]
        jsd = jensen_shannon(histograms[a], histograms[b])
        mean_j = float(np.nanmean(values)) if values else np.nan
        overlap[f"{a}|{b}"] = {
            "jsd": jsd, "matched_jaccard": mean_j, "matched_pairs": len(values),
            "identical_law": bool(np.isfinite(jsd) and jsd < 1e-12 and mean_j == 1.0),
        }
    return jsonable({
        "families": families_summary, "overlap": overlap,
        "common_pool_fraction": float(np.mean(all_eligible)) if all_eligible else np.nan,
        "examples": len(all_eligible),
        "notes": ["JSD/Jaccard describe mask laws only; no universal redundancy threshold",
                  "identical_law marks policies that may be merged without training",
                  "fallback draws are excluded from family-specific statistics; "
                  "mean_ratio_intention_to_treat includes them"],
    })
