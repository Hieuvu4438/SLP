"""Pre-run scheduling priority and protected/derived candidate choice (protocol 07 §5.2).

The priority is a transparent rank heuristic fixed before any candidate result is seen; it is
not a fitted predictor and not a quality estimate.  Ranks are computed within cardinality
only.  Missing values stay missing: a group without a valid TAG score cannot be prioritized,
and a proxy metric that is missing for any group of a cardinality is dropped for that whole
cardinality instead of being imputed.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .affinity import jsonable
from .families import candidate_id, canonical, families_of

PROTECTED_PAIRS = (("J", "T"), ("H", "C_h"), ("H", "W"))
PROTECTED_TRIPLES = (("H", "C_h", "T"), ("H", "W", "T"))
HAND = {"H", "C_h"}


def midrank(values):
    """``r(x) = (midrank(x) - 1) / (n - 1)`` with larger values better; ``n = 1`` gives .5."""
    valid = {k: float(v) for k, v in values.items() if v is not None and np.isfinite(v)}
    if not valid:
        return {k: None for k in values}
    names = sorted(valid)
    if len(names) == 1:
        return {k: (.5 if k in valid else None) for k in values}
    ranks = rankdata([valid[n] for n in names], method="average")
    scaled = {n: float((r - 1) / (len(names) - 1)) for n, r in zip(names, ranks, strict=True)}
    return {k: scaled.get(k) for k in values}


def _finite(x):
    return x is not None and np.isfinite(x)


def priority_table(groups, *, tag_weight=.5, mix_weight=.5, proxies=("A_geo", "A_txt")):
    """Compute ``R_tag``, ``R_proxy`` and ``P_priority`` for each group, within cardinality."""
    rows = []
    for size in sorted({g["size"] for g in groups}):
        members = [g for g in groups if g["size"] == size]
        r_mean = midrank({g["group"]: g["mean_incoming"] for g in members})
        r_worst = midrank({g["group"]: g["worst_incoming"] for g in members})
        usable = [p for p in proxies if all(_finite(g.get(p)) for g in members)]
        r_proxy = {p: midrank({g["group"]: g[p] for g in members}) for p in usable}
        for g in members:
            name = g["group"]
            tag = (tag_weight * r_mean[name] + (1 - tag_weight) * r_worst[name]
                   if r_mean[name] is not None and r_worst[name] is not None else None)
            proxy = (float(np.mean([r_proxy[p][name] for p in usable])) if usable else None)
            if tag is None:
                priority = None
            elif proxy is None:
                priority = tag
            else:
                priority = mix_weight * tag + (1 - mix_weight) * proxy
            rows.append(g | {"r_mean_incoming": r_mean[name], "r_worst_incoming": r_worst[name],
                             **{f"r_{p}": r_proxy[p][name] for p in usable},
                             "proxies_used": usable, "R_tag": tag, "R_proxy": proxy,
                             "P_priority": priority})
    for size in sorted({r["size"] for r in rows}):
        members = [r for r in rows if r["size"] == size]
        order = sorted((r for r in members if r["P_priority"] is not None),
                       key=lambda r: (-r["P_priority"], r["group"]))
        for position, r in enumerate(order, 1):
            r["rank_within_size"] = position
        for r in members:
            r.setdefault("rank_within_size", None)
    return rows


def with_sensitivity(groups, weights=(.25, .75), **kwargs):
    """Primary table plus within-size ranks under alternative fixed weights (report only)."""
    primary = priority_table(groups, **kwargs)
    for w in weights:
        alt = {r["group"]: r["rank_within_size"]
               for r in priority_table(groups, tag_weight=w, mix_weight=w, **kwargs)}
        for r in primary:
            r[f"rank_within_size_w{w:g}"] = alt[r["group"]]
    return primary


def _pairs(table):
    return {r["group"]: r for r in table if r["size"] == 2}


def diverse(group):
    """Cross-articulator: at least one hand-only family and at least one non-hand family."""
    families = set(families_of(group))
    return bool(families & HAND) and bool(families - HAND)


def choose_pairs(table, protected=PROTECTED_PAIRS):
    """P-best and P-discord, chosen before any pair is trained (07 §5.1 table, §5.2 step 4)."""
    pairs = _pairs(table)
    protected_ids = {candidate_id(p) for p in protected}
    open_pairs = [r for name, r in sorted(pairs.items())
                  if name not in protected_ids and r["P_priority"] is not None]
    decisions = {"protected": sorted(protected_ids)}
    if not open_pairs:
        return decisions | {"P-best": None, "P-discord": None,
                            "reason": "no unprotected pair with a valid priority"}
    ranked = sorted(open_pairs, key=lambda r: (-r["P_priority"], r["group"]))
    best = ranked[0]
    tops = {best["group"]}
    for key in ("rank_within_size_w0.25", "rank_within_size_w0.75"):
        alt = [r for r in open_pairs if r.get(key) is not None]
        if alt:
            tops.add(min(alt, key=lambda r: (r[key], r["group"]))["group"])
    unstable = len(tops) > 1
    if unstable:
        # Rank instability under the fixed alternative weights: keep a cross-articulator option.
        choices = sorted(tops, key=lambda n: (not diverse(n), -pairs[n]["P_priority"], n))
        best = pairs[choices[0]]
    decisions["P-best"] = best["group"]
    decisions["P-best_reason"] = ("highest P_priority among unprotected pairs" if not unstable
                                  else f"top pair unstable under weight sensitivity {sorted(tops)};"
                                       " preferred a cross-articulator pair")
    remaining = [r for r in open_pairs if r["group"] != best["group"]]
    with_proxy = [r for r in remaining if r["R_proxy"] is not None and r["R_tag"] is not None]
    if with_proxy:
        pick = max(with_proxy, key=lambda r: (abs(r["R_tag"] - r["R_proxy"]), _neg_id(r["group"])))
        reason = (f"maximal |R_tag - R_proxy| = {abs(pick['R_tag'] - pick['R_proxy']):.3f} "
                  f"(R_tag {pick['R_tag']:.3f}, R_proxy {pick['R_proxy']:.3f})")
    elif remaining:
        tags = [r["R_tag"] for r in remaining]
        cut = float(np.quantile(tags, .25))
        bottom = [r for r in remaining if r["R_tag"] <= cut]
        pick = min(bottom, key=lambda r: (r["R_tag"], r["group"]))
        reason = f"proxy unavailable: bottom-quartile R_tag (<= {cut:.3f})"
    else:
        pick, reason = None, "no remaining pair"
    decisions["P-discord"] = pick["group"] if pick else None
    decisions["P-discord_reason"] = reason
    decisions["priority_unstable"] = unstable
    return decisions


def _neg_id(name):
    """Sort key making lexicographically smaller IDs win a ``max`` tie."""
    return tuple(-ord(c) for c in name)


def adaptive_triple(table, trained, exclude=PROTECTED_TRIPLES):
    """Highest-priority triple with at least one parent pair already trained at the same budget."""
    excluded = {candidate_id(t) for t in exclude}
    trained = set(trained)
    options = []
    for r in table:
        if r["size"] != 3 or r["group"] in excluded or r["P_priority"] is None:
            continue
        family = families_of(r["group"])
        parents = [candidate_id(tuple(f for f in family if f != drop)) for drop in family]
        observed = [p for p in parents if p in trained]
        if observed:
            options.append((r, observed))
    if not options:
        return None
    row, parents = min(options, key=lambda o: (-o[0]["P_priority"], o[0]["group"]))
    return {"group": row["group"], "parents_trained": parents, "P_priority": row["P_priority"]}


def adaptive_quad(table, triple, trained):
    """Highest-priority quad extending ``triple`` (which must be trained), at most one."""
    if triple not in set(trained):
        return None
    base = set(families_of(triple))
    options = [r for r in table if r["size"] == 4 and base < set(families_of(r["group"]))
               and r["P_priority"] is not None]
    if not options:
        return None
    row = min(options, key=lambda r: (-r["P_priority"], r["group"]))
    added = sorted(set(families_of(row["group"])) - base)
    return {"group": row["group"], "parent": triple, "added": added,
            "P_priority": row["P_priority"]}


def lock(path, payload):
    """Write the priority table once; any later change of content is refused."""
    path = Path(path)
    body = jsonable(payload)
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False,
                                       separators=(",", ":")).encode()).hexdigest()
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["content_sha256"] != digest:
            raise ValueError(f"Locked priority table changed: {path}")
        return existing
    record = {"content": body, "content_sha256": digest,
              "locked_at_unix": time.time(),
              "note": "recorded before any pair/triple/quad pilot result was observed"}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
    tmp.replace(path)
    return record


def protected_groups():
    return [candidate_id(canonical(p)) for p in (*PROTECTED_PAIRS, *PROTECTED_TRIPLES)]


def by_corpus(observations, families, *, steps=None):
    """Per-corpus first-order ranks and their macro average (07 §4.5, §10 multilingual).

    Each corpus is ranked within size on its own bank observations (affinity only, no proxy);
    the macro rank is the unweighted mean over corpora.  A group whose held-out first-order
    incoming affinity changes sign between corpora is flagged as not generalizing.
    """
    from .analysis import group_table

    corpora = sorted({o.get("corpus") for o in observations if o.get("corpus") is not None})
    per, signs = {}, {}
    for corpus in corpora:
        subset = [o for o in observations if o.get("corpus") == corpus]
        found = sorted({o["step"] for o in subset})
        use = [s for s in (steps or found) if s in found]
        table = group_table(subset, families, steps=use)
        per[corpus] = {r["group"]: r["R_tag"] for r in priority_table(table, proxies=())}
        signs[corpus] = {r["group"]: r.get("mean_incoming") for r in table}
    groups = sorted({g for ranks in per.values() for g in ranks})
    rows = []
    for g in groups:
        ranks = [per[c].get(g) for c in corpora]
        finite = [r for r in ranks if r is not None and np.isfinite(r)]
        values = [signs[c].get(g) for c in corpora]
        known = [v for v in values if v is not None and np.isfinite(v)]
        rows.append({"group": g, "size": len(families_of(g)),
                     **{f"R_tag_{c}": per[c].get(g) for c in corpora},
                     "R_tag_macro": float(np.mean(finite)) if len(finite) == len(corpora) else None,
                     "sign_consistent": (len({np.sign(v) for v in known}) <= 1
                                         if len(known) == len(corpora) else None)})
    return {"corpora": corpora, "rows": rows,
            "note": "reported beside the PHX lock; a sign change means 'does not generalize'"}
