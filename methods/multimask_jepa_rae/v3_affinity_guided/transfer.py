"""Matched transfer estimands and signal validity (protocol 07 §7.2-§7.4, §9).

``Q = -E_geo`` where ``E_geo`` is the v2 operational score relative to J-only trained at the same
fidelity.  Every contrast is a paired, cluster-bootstrapped difference on identical development
IDs (``v2.select.paired_delta``).  Because both arms share the same J denominator, the paired
log-ratio between two candidates equals the difference of their ``E_geo`` values.
"""

import math

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

from ..v2_controlled_native25.evaluate import GEO
from ..v2_controlled_native25.select import paired_delta
from .families import candidate_id, families_of

MARGIN = -math.log(.98)  # 2% relative geometric composite, ~0.0202 in Q units


def contrast(candidate, reference, *, seed, draws, weights=GEO):
    """``Q(candidate) - Q(reference)`` with a paired bootstrap 95% interval (higher is better)."""
    d = paired_delta(candidate["per_clip"], reference["per_clip"], weights, seed=seed, draws=draws)
    lo, hi = d["ci95"]
    return {"delta_q": -d["delta"], "ci95": [-hi, -lo], "clusters": d["clusters"],
            "draws": d["draws"]}


def classify(delta, ci, margin=MARGIN, *, guards_ok=True):
    """Practical classification of one contrast (metric specific, no universal label)."""
    lo, hi = ci
    if not all(np.isfinite([delta, lo, hi])):
        return "uncertain"
    if -margin < lo and hi < margin:
        return "redundant_under_budget"
    if delta > margin and lo > 0:
        return "positive" if guards_ok else "uncertain"
    if delta < -margin and hi < 0:
        return "negative"
    return "uncertain"


def group_contrasts(name, results, *, seed, draws, margin=MARGIN, singles=None):
    """Δ_i, Δ_best, Δ_global, marginal contributions and leave-one-out for one trained group.

    ``results`` maps candidate name -> evaluation (``per_clip``, ``score`` = E_geo vs J, ``issues``)
    at one rung.  Missing constituents or parents are reported as unavailable, never imputed.
    """
    families = families_of(name)
    row = {"candidate": name, "size": len(families), "families": list(families)}
    target = results[name]
    q = {n: -r["score"] for n, r in results.items() if r.get("score") is not None}
    row |= {"q": q.get(name), "e_geo": target.get("score")}
    guards_ok = not target.get("issues")
    constituents = [candidate_id((f,)) for f in families]
    missing = [c for c in constituents if c not in results]
    row["missing_constituents"] = missing
    row["delta_i"] = {}
    for c in constituents:
        if c in results and c != name:
            row["delta_i"][c] = contrast(target, results[c], seed=seed, draws=draws)
    if len(families) > 1 and not missing:
        best = max(constituents, key=lambda c: (q[c], c))
        d = row["delta_i"][best]
        row |= {"best_constituent": best, "delta_best": d["delta_q"], "delta_best_ci95": d["ci95"],
                "transfer_vs_best": classify(d["delta_q"], d["ci95"], margin, guards_ok=guards_ok)}
    else:
        row |= {"best_constituent": None, "delta_best": None, "delta_best_ci95": None,
                "transfer_vs_best": "unavailable" if missing else "single"}
    pool = [n for n in (singles or [n for n in results if n.endswith("-only")]) if n in q]
    if pool and len(families) > 1:
        best_global = max(pool, key=lambda c: (q[c], c))
        d = contrast(target, results[best_global], seed=seed, draws=draws)
        row |= {"best_global_single": best_global, "delta_global": d["delta_q"],
                "delta_global_ci95": d["ci95"]}
    row["marginal"] = {}
    if len(families) > 1:
        for f in families:
            parent = candidate_id(tuple(x for x in families if x != f))
            if parent in results:
                d = contrast(target, results[parent], seed=seed, draws=draws)
                # MC(f | parent) = Q(parent + f) - Q(parent) = LOO_f of the group.
                row["marginal"][f] = {"parent": parent, "MC": d["delta_q"], "ci95": d["ci95"],
                                      "class": ("mask_marginal_harm" if d["delta_q"] < -margin
                                                and d["ci95"][1] < 0 else
                                                classify(d["delta_q"], d["ci95"], margin,
                                                         guards_ok=guards_ok))}
    row["guards_ok"] = guards_ok
    row["semantic_status"] = target.get("semantic_status", "unknown")
    return row


def correlations(x, y):
    """Rank and linear association on paired finite values; ``None`` when undefined."""
    pairs = [(a, b) for a, b in zip(x, y, strict=True)
             if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    out = {"n": len(pairs), "spearman": None, "kendall": None, "pearson": None}
    if len(pairs) < 3:
        return out
    a, b = map(np.asarray, zip(*pairs, strict=True))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return out
    out["spearman"] = float(spearmanr(a, b).statistic)
    out["kendall"] = float(kendalltau(a, b).statistic)
    out["pearson"] = float(pearsonr(a, b).statistic)
    return out


def sign_classification(signal, outcome, margin=MARGIN, min_per_class=2):
    """Positive/negative outcome outside the margin vs signal sign; F1/AUROC only if defined."""
    labelled = [(s, 1 if o > margin else 0) for s, o in zip(signal, outcome, strict=True)
                if s is not None and o is not None and np.isfinite(s) and np.isfinite(o)
                and abs(o) > margin]
    ambiguous = sum(1 for s, o in zip(signal, outcome, strict=True)
                    if o is not None and np.isfinite(o) and abs(o) <= margin)
    out = {"labelled": len(labelled), "ambiguous": ambiguous, "f1": None, "auroc": None}
    positives = sum(y for _, y in labelled)
    if positives < min_per_class or len(labelled) - positives < min_per_class:
        return out
    tp = sum(1 for s, y in labelled if s > 0 and y)
    fp = sum(1 for s, y in labelled if s > 0 and not y)
    fn = sum(1 for s, y in labelled if s <= 0 and y)
    out["f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    pos = [s for s, y in labelled if y]
    neg = [s for s, y in labelled if not y]
    out["auroc"] = float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))
    return out


SIGNALS = ("mean_incoming", "worst_incoming", "A_geo", "A_txt", "GCS_mean", "GCR_mean",
           "R_tag", "R_proxy", "P_priority")
OUTCOMES = ("delta_best", "delta_global", "q")


def signal_validity(priority_rows, transfer_rows, *, margin=MARGIN):
    """Association of locked early signals with measured transfer at one fidelity (§9)."""
    early = {r["group"]: r for r in priority_rows}
    joined = []
    for t in transfer_rows:
        if t["size"] < 2 or t["candidate"] not in early:
            continue
        joined.append((early[t["candidate"]], t))
    rows = []
    sizes = sorted({t["size"] for _, t in joined})
    for scope in [*sizes, "pooled"]:
        subset = [(e, t) for e, t in joined if scope == "pooled" or t["size"] == scope]
        for signal in SIGNALS:
            values = [e.get(signal) for e, _ in subset]
            for outcome in OUTCOMES:
                target = [t.get(outcome) for _, t in subset]
                row = {"scope": scope, "signal": signal, "outcome": outcome,
                       "groups": [t["candidate"] for _, t in subset],
                       **correlations(values, target)}
                if outcome != "q" and signal not in ("R_tag", "R_proxy", "P_priority",
                                                     "GCR_mean"):
                    row |= {f"sign_{k}": v for k, v in
                            sign_classification(values, target, margin).items()}
                if scope == "pooled":
                    row["caveat"] = "group size confounds pooled association"
                rows.append(row)
    return rows


def regret_and_recall(priority_rows, transfer_rows, ks=(1, 3, 5)):
    """Regret of the top-priority evaluated group and top-k recall, within each cardinality."""
    priority = {r["group"]: r["P_priority"] for r in priority_rows if r["P_priority"] is not None}
    out = {}
    for size in sorted({t["size"] for t in transfer_rows if t["size"] > 1}):
        evaluated = [t for t in transfer_rows if t["size"] == size and t["candidate"] in priority
                     and t.get("q") is not None]
        if not evaluated:
            continue
        best = max(evaluated, key=lambda t: (t["q"], t["candidate"]))
        ranked = sorted(evaluated, key=lambda t: (-priority[t["candidate"]], t["candidate"]))
        out[str(size)] = {"evaluated": [t["candidate"] for t in evaluated],
                          "best_observed": best["candidate"],
                          "top_priority": ranked[0]["candidate"],
                          "regret_q": best["q"] - ranked[0]["q"],
                          **{f"recall_top{k}": best["candidate"] in
                             [t["candidate"] for t in ranked[:k]] for k in ks},
                          "note": "best observed among trained groups, not a global optimum"}
    return out


def rank_stability(scores_a, scores_b):
    """Spearman of the same candidates' scores at two fidelities (lower E_geo better)."""
    common = sorted(set(scores_a) & set(scores_b))
    return {"common": common, **correlations([scores_a[c] for c in common],
                                             [scores_b[c] for c in common])}


def linear_contrast(arms, coefficients, *, seed, draws, weights=GEO):
    """Paired cluster bootstrap of ``sum_a c_a Q(a)`` with ``Q = -E_geo`` (07 §7.3, §8.4).

    ``arms`` are per-clip metric dicts on identical IDs; with coefficients summing to zero the
    J denominator cancels, so the contrast is a log-ratio composite.  Used for the awareness
    interactions ``I = Q(C0) - Q(C2) - Q(C3) + Q(C1)`` and ``Q11 - Q10 - Q01 + Q00``.
    """
    from collections import defaultdict

    from ..v2_controlled_native25.masks import rng_for
    from ..v2_controlled_native25.select import cluster

    if abs(sum(coefficients)) > 1e-12 or len(arms) != len(coefficients):
        raise ValueError("A linear contrast needs coefficients summing to zero, one per arm")
    keys = sorted(arms[0])
    if any(sorted(a) != keys for a in arms):
        raise ValueError("Contrast arms must share development IDs")
    strata = defaultdict(lambda: defaultdict(list))
    for key in keys:
        corpus, group = cluster(key)
        strata[corpus][group].append(key)
    rng = rng_for(seed, "bootstrap-contrast")
    w = np.asarray(list(weights.values()))
    c = np.asarray(coefficients, dtype=float)
    boots, totals = [], []
    for groups in strata.values():
        names = sorted(groups)
        mass = np.asarray([len(groups[g]) for g in names])
        values = np.array([[[sum(float(a[k][m]) for k in groups[g]) for m in weights]
                            for g in names] for a in arms])
        sample = rng.integers(len(names), size=(draws, len(names)))
        boot = np.log(values[:, sample, :].sum(2) / mass[sample].sum(1)[None, :, None])
        overall = np.log(values.sum(1) / mass.sum())
        boots.append(-(np.tensordot(c, boot, 1) @ w))
        totals.append(float(-(c @ overall) @ w))
    estimate = np.mean(boots, axis=0)
    return {"contrast_q": float(np.mean(totals)),
            "ci95": np.quantile(estimate, [.025, .975]).tolist(), "draws": draws}


def factorial(results, cells, *, seed, draws):
    """2x2 interaction ``Q11 - Q10 - Q01 + Q00`` from ``cells = {"00": name, ...}``."""
    names = [cells[k] for k in ("11", "10", "01", "00")]
    if any(n not in results for n in names):
        return {"status": "unavailable", "missing": [n for n in names if n not in results]}
    out = linear_contrast([results[n]["per_clip"] for n in names], [1, -1, -1, 1], seed=seed,
                          draws=draws)
    return out | {"cells": cells, "note": "placement-awareness interaction at fixed geometry"}
