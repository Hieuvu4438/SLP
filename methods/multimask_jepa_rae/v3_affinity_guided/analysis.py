"""Aggregate stored affinity observations into pair, group and finite-step tables.

Input records are written by ``measure.py``; each holds only sufficient statistics of one
observation (checkpoint x paired batch x mask draw): per-family losses, Gram matrices on the
training batch ``B`` (``K``), the held-out cross Gram ``Kval[i, j] = g_i^B . g_j^B'`` and the
dot products with fitted proxy gradients.  Every group score is derived from those, without new
backward passes (07 §4.2).  Ranking inputs use the TAG/ETAP order of operations: average the
directed pairwise affinity over observations within a checkpoint, give each predeclared
checkpoint equal weight, then form group incoming affinities.  Per-observation group averages
are reported next to them for transparency.
"""

import itertools
from collections import defaultdict

import numpy as np

from .affinity import (array, conflict_rate, cosine, cross_cosine, distribution, first_order,
                       group_gradient, incoming, magnitude_similarity, relative_change,
                       summarize_incoming, time_average, weight_vector)
from .families import candidate_id, equal_mixture

PROXIES = ("geo", "txt")


def _observation_arrays(obs):
    K, Kval = array(obs["K"]), array(obs["Kval"])
    LB, LV = array(obs["L_B"]), array(obs["L_V"])
    C, n, ok = cosine(K)
    nV = np.sqrt(np.clip(np.diag(array(obs["KV"])), 0, None)) if obs.get("KV") is not None \
        else np.full(len(n), np.nan)
    okV = np.isfinite(nV) & (nV > 0)
    return K, Kval, LB, LV, C, n, ok, nV, okV


def checkpoint_steps(observations, steps=None):
    found = sorted({o["step"] for o in observations})
    if steps is None:
        return found
    missing = sorted(set(steps) - set(found))
    if missing:
        raise ValueError(f"Missing affinity checkpoints {missing}")
    return sorted(steps)


def pair_table(observations, families, *, steps=None):
    """Directed pair diagnostics: GCS/GCR, magnitude similarity, first-order affinities."""
    steps = checkpoint_steps(observations, steps)
    n = len(families)
    cos_same, cos_val, mag = defaultdict(list), defaultdict(list), defaultdict(list)
    lin_same, lin_val = defaultdict(list), defaultdict(list)
    layer_cos = defaultdict(lambda: defaultdict(list))
    weighted_norm = defaultdict(list)
    for o in observations:
        if o["step"] not in steps:
            continue
        K, Kval, LB, LV, C, norm, ok, nV, okV = _observation_arrays(o)
        eta = o["eta"]
        lin_same[o["step"]].append(first_order(K, LB, eta))
        lin_val[o["step"]].append(first_order(Kval, LV, eta))
        cv = cross_cosine(Kval, norm, nV, ok, okV)
        ms = magnitude_similarity(np.where(ok, norm, np.nan))
        for i in range(n):
            weighted_norm[families[i]].append(norm[i] / n if ok[i] else np.nan)
            for j in range(n):
                cos_val[(i, j)].append(cv[i, j])
                if i < j:
                    cos_same[(i, j)].append(C[i, j])
                    mag[(i, j)].append(ms[i, j])
        for layer, mats in o.get("layers", {}).items():
            Cl = cosine(array(mats["K"]))[0]
            for i in range(n):
                for j in range(i + 1, n):
                    layer_cos[layer][(i, j)].append(Cl[i, j])
    avg_same = time_average(lin_same)[0]
    avg_val, count_val, steps_val = time_average(lin_val)
    rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = sorted((i, j))
            row = {"source": families[i], "target": families[j],
                   "A_lin_same": avg_same[i, j], "A_lin_heldout": avg_val[i, j],
                   "heldout_observations": int(count_val[i, j]),
                   "heldout_checkpoints": int(steps_val[i, j]),
                   "heldout_cos": distribution(cos_val[(i, j)])}
            gcs = cos_same[(a, b)]
            row |= {"GCS": distribution(gcs), "GCR": conflict_rate(gcs),
                    "GCR_sens_-0.05": conflict_rate(gcs, -.05),
                    "magnitude_similarity": distribution(mag[(a, b)])["mean"],
                    "layer_GCS_mean": {layer: distribution(v[(a, b)])["mean"]
                                       for layer, v in layer_cos.items()}}
            rows.append(row)
    norms = {f: distribution(v) for f, v in weighted_norm.items()}
    return rows, norms


def _proxy_terms(obs, proxy, families):
    entry = obs.get("proxy", {}).get(proxy)
    if not entry or not entry.get("valid"):
        return None
    dots = array(entry["dot_B"])
    loss, norm = entry["loss"], entry["norm"]
    if loss is None or not np.isfinite(loss) or loss <= 0 or not norm:
        return None
    return dots, float(loss), float(norm)


def group_table(observations, families, *, steps=None, groups=None, weights=None):
    """Scores for every group (default: all subsets of size 2-4) with equal mixture weights."""
    steps = checkpoint_steps(observations, steps)
    if groups is None:
        groups = [tuple(families[i] for i in idx) for size in (2, 3, 4)
                  for idx in itertools.combinations(range(len(families)), size)]
    lin_same, lin_val = defaultdict(list), defaultdict(list)
    per_obs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for o in observations:
        if o["step"] not in steps:
            continue
        K, Kval, LB, LV, C, norm, ok, nV, okV = _observation_arrays(o)
        lin_same[o["step"]].append(first_order(K, LB, o["eta"]))
        lin_val[o["step"]].append(first_order(Kval, LV, o["eta"]))
        A_val = first_order(Kval, LV, o["eta"])
        proxies = {name: _proxy_terms(o, name, families) for name in PROXIES}
        for group in groups:
            w = (weights or {}).get(group) or equal_mixture(group)
            p = weight_vector(w, families)
            stats = group_gradient(K, p)
            gid = candidate_id(group)
            bucket = per_obs[gid][o["step"]]
            members = p > 0
            bucket["cos_to_group"].append(np.nanmean(stats["cos"][members])
                                          if np.isfinite(stats["cos"][members]).all() else np.nan)
            bucket["min_cos_to_group"].append(np.min(stats["cos"][members])
                                              if np.isfinite(stats["cos"][members]).all() else np.nan)
            bucket["cos_loo"].append(np.nanmean(stats["cos_loo"][members])
                                     if np.isfinite(stats["cos_loo"][members]).all() else np.nan)
            bucket["r_cancel"].append(stats["r_cancel"])
            bucket["mean_incoming_obs"].append(summarize_incoming(incoming(A_val, p), p)["mean_incoming"])
            for name, terms in proxies.items():
                if terms is None or not np.isfinite(stats["norm"]) or stats["norm"] <= 0:
                    bucket[f"A_{name}"].append(np.nan)
                    bucket[f"D_{name}"].append(np.nan)
                    continue
                dots, loss, gnorm = terms
                if not np.isfinite(dots[members]).all():
                    bucket[f"A_{name}"].append(np.nan)
                    bucket[f"D_{name}"].append(np.nan)
                    continue
                dot = float(p[members] @ dots[members])
                bucket[f"A_{name}"].append(o["eta"] * dot / loss)
                bucket[f"D_{name}"].append(dot / (stats["norm"] * gnorm))
    A_same = time_average(lin_same)[0]
    A_val = time_average(lin_val)[0]
    pairs, _ = pair_table(observations, families, steps=steps)
    gcs = {(r["source"], r["target"]): r for r in pairs}
    rows = []
    for group in groups:
        w = (weights or {}).get(group) or equal_mixture(group)
        p = weight_vector(w, families)
        gid = candidate_id(group)
        row = {"group": gid, "size": len(group), "families": list(group),
               "weights": {f: w[f] for f in group}}
        row |= summarize_incoming(incoming(A_val, p), p)
        same = summarize_incoming(incoming(A_same, p), p)
        row |= {"mean_incoming_same_batch": same["mean_incoming"],
                "worst_incoming_same_batch": same["worst_incoming"],
                "incoming_heldout": {f: v for f, v in zip(families, incoming(A_val, p)) if f in group}}
        for key in ("cos_to_group", "min_cos_to_group", "cos_loo", "r_cancel", "mean_incoming_obs",
                    *(f"{k}_{name}" for name in PROXIES for k in ("A", "D"))):
            by_step = {s: [np.asarray(v) for v in per_obs[gid][s][key]] for s in steps
                       if per_obs[gid][s][key]}
            row[key] = float(time_average(by_step)[0]) if by_step else np.nan
        pair_rows = [gcs[(a, b)] for ia, a in enumerate(group) for b in group[ia + 1:]]
        means = [r["GCS"]["mean"] for r in pair_rows]
        rates = [r["GCR"] for r in pair_rows]
        row |= {"GCS_mean": float(np.mean(means)) if np.isfinite(means).all() else np.nan,
                "GCS_min": float(np.min(means)) if np.isfinite(means).all() else np.nan,
                "GCR_mean": float(np.mean(rates)) if np.isfinite(rates).all() else np.nan,
                "GCR_max": float(np.max(rates)) if np.isfinite(rates).all() else np.nan,
                "observations": int(sum(len(per_obs[gid][s]["r_cancel"]) for s in steps))}
        rows.append(row)
    return rows


def finite_tables(finite_records, observations, families, *, steps=None):
    """Exact TAG lookahead, its first-order counterpart and sign/curvature diagnostics."""
    lookup = {(o["step"], o["batch"], o["draw"]): o for o in observations}
    by_mode = defaultdict(lambda: defaultdict(list))
    residuals, agreement = defaultdict(list), defaultdict(list)
    sensitivity = defaultdict(list)
    for r in finite_records:
        if r.get("kind", "pair") != "pair" or (steps is not None and r["step"] not in steps):
            continue
        A = relative_change(np.asarray(r["L_before"])[None, :], array(r["L_after"]))
        tag = (r["track"], r["mode"], r.get("scale", 1.0))
        by_mode[tag][r["step"]].append(A)
        o = lookup.get((r["step"], r["batch"], r["draw"]))
        if o is None or r["mode"] != "sgd":
            continue
        cross = array(o["Kval"] if r["track"] == "heldout" else o["K"])
        L = array(o["L_V"] if r["track"] == "heldout" else o["L_B"])
        lin = first_order(cross, L, o["eta"] * r.get("scale", 1.0))
        off = ~np.eye(len(families), dtype=bool)
        both = np.isfinite(A) & np.isfinite(lin) & off
        residuals[tag].extend((A - lin)[both].tolist())
        agreement[tag].extend((np.sign(A[both]) == np.sign(lin[both])).tolist())
        if r.get("scale", 1.0) != 1.0:
            sensitivity[(r["track"], r["step"], r["batch"], r["draw"])].append((r["scale"], A))
    tables = {}
    for tag, data in by_mode.items():
        avg, count, n_steps = time_average(data)
        tables["/".join(map(str, tag))] = {
            "A": avg, "observations": count, "checkpoints": n_steps,
            "curvature_residual": distribution(residuals[tag]),
            "sign_agreement_with_first_order": float(np.mean(agreement[tag]))
            if agreement[tag] else np.nan}
    # eta/2 and 2eta lookaheads against the primary eta on the same observation.
    primary = defaultdict(dict)
    for r in finite_records:
        if r.get("kind", "pair") == "pair" and r["mode"] == "sgd" and r.get("scale", 1.0) == 1.0:
            primary[(r["track"], r["step"], r["batch"], r["draw"])] = relative_change(
                np.asarray(r["L_before"])[None, :], array(r["L_after"]))
    flips = []
    for key, rows in sensitivity.items():
        base = primary.get(key)
        if base is None:
            continue
        for _, A in rows:
            both = np.isfinite(A) & np.isfinite(base) & ~np.eye(len(families), dtype=bool)
            flips.extend((np.sign(A[both]) != np.sign(base[both])).tolist())
    tables["eta_sensitivity_sign_flip_rate"] = float(np.mean(flips)) if flips else np.nan
    return tables


def exact_group_incoming(A, families, groups=None):
    """Group incoming scores from the time-averaged exact pairwise TAG matrix (subset)."""
    rows = {}
    for group in groups or []:
        p = weight_vector(equal_mixture(group), families)
        rows[candidate_id(group)] = summarize_incoming(incoming(A, p), p)
    return rows


def group_direct(finite_records):
    """Direct finite group updates ``A_{S->j}``, leave-one ``A_{-j->j}`` and proxy steps."""
    out = defaultdict(lambda: defaultdict(list))
    for r in finite_records:
        if r.get("kind") not in {"group", "proxy"}:
            continue
        value = float(relative_change(r["L_before"], r["L_after"]))
        if r["kind"] == "group":
            out[r["group"]][f"{r['source']}->{r['target']}"].append(value)
            if r.get("pairwise_prediction") is not None:
                out[r["group"]][f"{r['source']}->{r['target']}/pairwise_prediction"].append(
                    r["pairwise_prediction"])
        else:
            out[r["group"]][f"proxy_{r['proxy']}"].append(value)
    return {g: {k: distribution(v) for k, v in cells.items()} for g, cells in out.items()}


def long_rows(observations, finite_records, families):
    """Long-format ``affinity_observations`` rows (07 §11.3)."""
    rows = []
    for o in observations:
        K, Kval, LB, LV, C, norm, ok, nV, okV = _observation_arrays(o)
        A_same = first_order(K, LB, o["eta"])
        A_val = first_order(Kval, LV, o["eta"])
        cv = cross_cosine(Kval, norm, nV, ok, okV)
        base = {k: o.get(k) for k in ("trajectory", "step", "checkpoint_sha256", "batch", "draw",
                                      "bank_B_sha256", "bank_V_sha256", "corpus", "predictor",
                                      "parameters", "eta")}
        for i, fi in enumerate(families):
            for j, fj in enumerate(families):
                na = o["na"].get(fi) or o["na"].get(fj)
                rows.append(base | {"kind": "gram", "layer": "all", "i": fi, "j": fj,
                                    "norm_i": norm[i], "norm_j": norm[j], "dot_same": K[i, j],
                                    "cos_same": C[i, j], "gcr_flag": bool(C[i, j] < 0)
                                    if np.isfinite(C[i, j]) else None,
                                    "dot_heldout": Kval[i, j], "cos_heldout": cv[i, j],
                                    "L_before_same": LB[j], "L_before_heldout": LV[j],
                                    "A_lin_same": A_same[i, j], "A_lin_heldout": A_val[i, j],
                                    "na_reason": na})
        for layer, mats in o.get("layers", {}).items():
            Cl = cosine(array(mats["K"]))[0]
            for i, fi in enumerate(families):
                for j, fj in enumerate(families):
                    if i < j:
                        rows.append(base | {"kind": "gram", "layer": layer, "i": fi, "j": fj,
                                            "cos_same": Cl[i, j]})
        for name in PROXIES:
            entry = o.get("proxy", {}).get(name) or {}
            dots = array(entry.get("dot_B") or [None] * len(families))
            for i, fi in enumerate(families):
                rows.append(base | {"kind": f"proxy_{name}", "layer": "all", "i": fi, "j": name,
                                    "dot_heldout": dots[i], "L_before_heldout": entry.get("loss"),
                                    "norm_j": entry.get("norm"), "proxy_head_sha256": entry.get("head_sha256"),
                                    "na_reason": None if entry.get("valid") else entry.get("reason")})
    for r in finite_records:
        base = {k: r.get(k) for k in ("trajectory", "step", "batch", "draw", "track", "mode",
                                      "scale", "eta", "kind", "group", "source", "target", "proxy")}
        if r.get("kind", "pair") == "pair":
            A = relative_change(np.asarray(r["L_before"])[None, :], array(r["L_after"]))
            for i, fi in enumerate(families):
                for j, fj in enumerate(families):
                    rows.append(base | {"kind": f"finite_{r['track']}_{r['mode']}", "i": fi,
                                        "j": fj, "L_before": r["L_before"][j],
                                        "L_after": array(r["L_after"])[i, j], "A_finite": A[i, j],
                                        "delta_norm": r["delta_norm"][i]})
        else:
            rows.append(base | {"L_before": r["L_before"], "L_after": r["L_after"],
                                "A_finite": float(relative_change(r["L_before"], r["L_after"])),
                                "delta_norm": r.get("delta_norm")})
    return rows
