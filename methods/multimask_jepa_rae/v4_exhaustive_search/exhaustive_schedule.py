"""Promotion and matched comparisons for the fixed-pool search."""

import itertools

from ..v2_controlled_native25.masks import rng_for
from ..v3_affinity_guided import families as fam, ranking, transfer

LADDER = {"L1": "A", "L2": "B", "L3": "C", "L4": "X", "L5": "D"}


def parents(name):
    families = fam.families_of(name)
    return [fam.candidate_id(tuple(f for f in families if f != dropped))
            for dropped in families if len(families) > 1]


def grade(ci, margin, guarded):
    lo, hi = ci
    if lo > margin and not guarded:
        return "positive"
    if hi < -margin:
        return "negative"
    if lo >= -margin and hi <= margin:
        return "equivalent_at_rung"
    return "uncertain"


def compare(scored, active, *, seed, draws, margin):
    """Emit all expected contrasts for active groups, including explicit missing cells."""
    q = {n: -r["score"] for n, r in scored.items()}
    singles = [n for n in q if n.endswith("-only")]
    best_global = max(singles, key=lambda n: (q[n], n)) if singles else None
    edges, interactions, groups = [], [], []
    kwargs = {"seed": seed, "draws": draws}
    for name in active:
        families = fam.families_of(name)
        if len(families) < 2:
            continue
        constituents = [fam.candidate_id((f,)) for f in families]
        best = max(constituents, key=lambda n: (q[n], n)) if set(constituents) <= q.keys() else None
        group = {"candidate": name, "q": q.get(name), "size": len(families),
                 "best_constituent": best, "best_global_single": best_global,
                 "delta_best": None, "delta_global": None}
        for kind, controls in (("parent", parents(name)), ("constituent", constituents),
                               ("best_constituent", [best]), ("best_global_single", [best_global])):
            for control in controls:
                missing = [n for n in (name, control) if n not in scored]
                row = {"candidate": name, "comparator": control, "type": kind,
                       "same_rung": not missing, "missing": missing, "label": "unavailable"}
                if not missing:
                    a, b = scored[name], scored[control]
                    d = transfer.contrast(a, b, **kwargs)
                    row |= d | {"label": grade(d["ci95"], margin, a["issues"]),
                                "issues": a["issues"], "comparator_issues": b["issues"],
                                "by_metric": {m: transfer.contrast(a, b, weights={m: 1}, **kwargs)
                                              for m in transfer.GEO}}
                    if kind == "best_constituent":
                        group["delta_best"] = d["delta_q"]
                    if kind == "best_global_single":
                        group["delta_global"] = d["delta_q"]
                edges.append(row)
        groups.append(group)
        for i, j in itertools.combinations(families, 2):
            background = tuple(f for f in families if f not in (i, j))
            if not background:
                continue
            cells = [name, fam.candidate_id((*background, i)), fam.candidate_id((*background, j)),
                     fam.candidate_id(background)]
            missing = [n for n in cells if n not in scored]
            row = {"candidate": name, "added": [i, j], "background": list(background),
                   "cells": cells, "missing": missing, "same_rung": not missing}
            if not missing:
                row |= transfer.linear_contrast([scored[n]["per_clip"] for n in cells],
                                                [1, -1, -1, 1], **kwargs)
            interactions.append(row)
    return edges, interactions, groups


def stability(previous, current, margin):
    earlier, later = ({n: r["score"] for n, r in report["candidates"].items()
                       if r.get("score") is not None} for report in (previous, current))
    common = sorted(earlier.keys() & later.keys())
    s = transfer.rank_stability(earlier, later)
    if not common:
        return s | {"retention_top3": None, "regret_top3": None, "rescued_near_best": []}
    before = sorted(common, key=lambda n: (earlier[n], n))
    after = sorted(common, key=lambda n: (later[n], n))
    full = sorted(earlier, key=lambda n: (earlier[n], n))
    k = min(3, len(common))
    best = later[after[0]]
    return s | {"retention_top3": len(set(before[:k]) & set(after[:k])) / k,
                "regret_top3": min(later[n] for n in before[:k]) - best,
                "rescued_near_best": [n for n in full[len(full) // 2:] if n in later
                                      and later[n] <= best + margin],
                "previous_ranking": before, "current_ranking": after,
                "audit_selected_before_current": current["promotion"]}


def promote(previous, first, rung, cap, priority, options, stability_report=None, *,
            per_clip=None, bootstrap_seed=17, draws=2000):
    rows = previous["candidates"]
    available = {n: r for n, r in rows.items() if r.get("score") is not None}
    ordered = sorted(available, key=lambda n: (bool(available[n]["issues"]),
                                              available[n]["score"], n))
    if "J-only" not in available:
        raise ValueError("No same-rung J-only result")
    reasons = {"J-only": {"reason": "matched reference"}}

    def add(name, reason, **extra):
        reasons.setdefault(name, {"reason": reason} | extra)

    s = stability_report or {}
    unstable = bool(s and (s["n"] < 8 or s["spearman"] is None
                           or s["spearman"] < options["rank_correlation_warning"]
                           or s["rescued_near_best"]))
    if rung == "L2":
        for name in available:
            if name.endswith("-only"):
                add(name, "protected single")
        if options["protect_ref5_l2"] and "REF5" in available:
            add("REF5", "protected five-family reference")
    if rung in {"L3", "L4", "L5"}:
        hypothesis = next((n for n in ordered if n != "J-only"), "J-only")
        if rung == "L5":
            add(hypothesis, "best feasible observed alternative")
            hypothesis = next((n for n in ordered if len(fam.families_of(n)) > 1), hypothesis)
            strongest_single = next(n for n in ordered if n.endswith("-only"))
            add(strongest_single, "strongest observed single for final contrasts")
        add(hypothesis, "best feasible observed alternative")
        first_rows = first["candidates"]
        singles = [fam.candidate_id((f,)) for f in fam.families_of(hypothesis)]
        if len(singles) > 1:
            matched = {n: rows[n]["score"] for n in singles if n in available}
            first_scores = {n: first_rows[n]["score"] for n in singles
                            if first_rows[n].get("score") is not None}
            best = min(matched, key=matched.get) if len(matched) == len(singles) else \
                min(first_scores, key=first_scores.get, default=None)
            if best:
                add(best, f"constituent control for {hypothesis}")
            selected_parents = parents(hypothesis)
            if rung == "L5":
                parent_scores = {n: first_rows[n]["score"] for n in selected_parents
                                 if first_rows[n].get("score") is not None}
                strongest = {n: rows[n]["score"] for n in selected_parents if n in available}
                selected_parents = [min(strongest or parent_scores, key=(strongest or parent_scores).get)] \
                    if strongest or parent_scores else []
            for parent in selected_parents:
                if first_rows[parent].get("score") is not None:
                    add(parent, f"immediate parent control for {hypothesis}")

    remaining = [n for n in ordered if n not in reasons]
    open_slots = max(0, cap - len(reasons))
    audit_slots = max(1 if rung != "L2" else 2, round(open_slots * .2)) if (
        rung != "L5" and remaining and (open_slots or rung == "L2")) else 0
    uncertain_slots = max(1, round(open_slots * .2)) if (
        rung != "L5" and open_slots > audit_slots) else 0
    top_slots = max(0, open_slots - audit_slots - uncertain_slots)
    if rung == "L2":
        for size in (2, 3, 4):
            chosen = next((n for n in remaining if len(fam.families_of(n)) == size), None)
            if chosen and top_slots:
                add(chosen, f"best observed at cardinality {size}")
                top_slots -= 1
    for n in [n for n in remaining if n not in reasons][:top_slots]:
        add(n, "observed generation with guards")

    remaining = [n for n in ordered if n not in reasons]
    if remaining and uncertain_slots:
        affinity = {r["group"]: r["P_priority"] for r in priority["rows"]}
        observed = ranking.midrank({n: -r["score"] for n, r in available.items()})
        cutoff = next(reversed(reasons))
        uncertainties = {}
        for name in remaining:
            if per_clip and name in per_clip and cutoff in per_clip:
                d = transfer.contrast(per_clip[name], per_clip[cutoff], seed=bootstrap_seed,
                                      draws=draws)
                uncertainties[name] = d["ci95"]
        choices = sorted(remaining, key=lambda n: (
            not (n in uncertainties and uncertainties[n][1] >= 0),
            -abs((affinity.get(n) if affinity.get(n) is not None else .5) - observed[n]), n))
        for n in choices[:uncertain_slots]:
            add(n, "paired cutoff uncertainty or affinity discordance",
                comparison=cutoff, paired_ci95=uncertainties.get(n))

    rng = rng_for(options["random_audit_seed"], rung)
    by_score = sorted(available, key=lambda n: (available[n]["score"], n))
    half = len(by_score) // 2
    strata = {"low": by_score[3 * len(by_score) // 4:],
              "middle": by_score[len(by_score) // 4:3 * len(by_score) // 4],
              "remaining": by_score}
    for k in range(audit_slots):
        label = ("low", "middle", "remaining")[min(k, 2)]
        pool = [n for n in (strata[label] if label != "low" else
                           strata[label] or by_score[half:]) if n not in reasons]
        if not pool:
            pool = [n for n in by_score if n not in reasons]
            label = "remaining"
        if pool:
            name = pool[int(rng.integers(len(pool)))]
            add(name, f"random audit: {label}", draw_pool=pool,
                conditional_probability=1 / len(pool))
    if unstable and rung != "L5":
        first_by_score = sorted((n for n, r in first["candidates"].items()
                                 if r.get("score") is not None and n not in available
                                 and n not in reasons),
                                key=lambda n: (first["candidates"][n]["score"], n))
        rescue_sizes = {len(fam.families_of(n)) for n in s["rescued_near_best"]}
        near = [n for n in first_by_score if len(fam.families_of(n)) in rescue_sizes]
        if first_by_score:
            add((near or first_by_score)[0], "widened after unstable rung ranking")
        if len(first_by_score) > 1:
            pool = [n for n in first_by_score[len(first_by_score) // 2:] if n not in reasons]
            if pool:
                add(pool[int(rng.integers(len(pool)))], "widened low-rank rescue",
                    draw_pool=pool, conditional_probability=1 / len(pool))
    return {"active": list(reasons), "reasons": reasons, "nominal": cap,
            "rank_warning": unstable,
            "excluded": {n: ("outside promotion budget" if n in available else
                             rows[n].get("failure", "no valid generation"))
                         for n in rows if n not in reasons}}
