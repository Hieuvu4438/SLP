"""First-order and direct virtual updates for every registered eligible policy."""

import time
from collections import defaultdict

import numpy as np
import torch

from ..soke_eval import sha256
from ..v3_affinity_guided import analysis, families, measure, proxies, ranking
from ..v3_affinity_guided.affinity import array, cosine, first_order, group_gradient, incoming, relative_change
from ..v3_affinity_guided.affinity import summarize_incoming, weight_vector
from ..v3_affinity_guided.study import read_jsonl, write_jsonl, write_parquet


def group_rows(obs, policies):
    families = obs["families"]
    K = array(obs["K"])
    same = first_order(K, array(obs["L_B"]), obs["eta"])
    heldout = first_order(array(obs["Kval"]), array(obs["L_V"]), obs["eta"])
    cos = cosine(K)[0]
    for name, weights in policies.items():
        p = weight_vector(weights, families)
        subset = np.flatnonzero(p)
        group = group_gradient(K, p)
        pairs = cos[np.ix_(subset, subset)][np.triu_indices(len(subset), 1)]
        pairs = pairs[np.isfinite(pairs)]
        row = {k: obs[k] for k in ("step", "batch", "draw", "corpus", "trajectory", "population",
                                  "eta", "checkpoint_sha256", "rows_B", "rows_V")}
        row |= {"group": name, "size": len(weights), "kind": "group_first_order",
                "norm": group["norm"], "r_cancel": group["r_cancel"],
                "GCS_mean": pairs.mean() if pairs.size else None,
                "GCS_min": pairs.min() if pairs.size else None,
                "GCR_mean": (pairs < 0).mean() if pairs.size else None,
                "valid_pair_count": pairs.size,
                "incoming_same": summarize_incoming(incoming(same, p), p)["mean_incoming"],
                "na_reason": None if np.isfinite(group["norm"]) else
                "; ".join(sorted({obs["na"].get(f) or "undefined gradient" for f in weights}))}
        row |= summarize_incoming(incoming(heldout, p), p)
        for target, f in enumerate(families):
            values = heldout[subset, target]
            yield row | {"target": f, "A_first_order": p[subset] @ values}
        for proxy, o in obs.get("proxy", {}).items():
            dot = float(p[subset] @ array(o["dot_B"])[subset]) if o["valid"] else None
            valid_dot = dot is not None and np.isfinite(dot)
            yield row | {"kind": "proxy_first_order", "target": proxy,
                         "A_first_order": obs["eta"] * dot / o["loss"] if valid_dot else None,
                         "DGA": dot / (group["norm"] * o["norm"])
                         if valid_dot and np.isfinite(group["norm"]) and group["norm"] > 0 else None,
                         "na_reason": o.get("reason") or row["na_reason"]}


def exact_rows(meter, obs, cache, policies, full):
    # Cache each virtual update once per mixture. Parent rows serve leave-one-out comparisons.
    families = obs["families"]
    losses = array(obs["L_V"])
    for name, weights in policies.items():
        subset = [families.index(f) for f in weights]
        p = torch.tensor(list(weights.values()), dtype=torch.float32)
        g = (p[:, None] * cache["G_B"][subset]).sum(0) / p.sum()
        base = {k: obs[k] for k in ("step", "batch", "draw", "corpus", "trajectory", "population",
                                   "eta", "checkpoint_sha256", "rows_B", "rows_V")}
        base |= {"group": name, "delta_norm": float(g.double().norm()) * meter.eta}
        if not torch.isfinite(g).all():
            for f in families:
                yield base | {"kind": "group_exact", "target": f, "A_exact": None,
                              "na_reason": "nonfinite source gradient"}
            continue
        after = np.asarray(meter.lookahead(-meter.eta * g, cache["ctx_V"]))
        changes = relative_change(losses, after)
        for f, before, value, change in zip(families, losses, after, changes, strict=True):
            yield base | {"kind": "group_exact", "target": f, "L_before": before,
                          "L_after": value, "A_exact": change}
        if full is not None:
            for row in meter.finite_proxy(base, g, name, full):
                before, value = row["L_before"], row["L_after"]
                yield row | {"target": row["proxy"], "kind": "proxy_exact",
                             "A_exact": float(relative_change(before, value))
                             if before is not None and value is not None else None}


def measure_checkpoint(study, model, step, checkpoint, directory, trajectory, scope, policies,
                       bank, *, batches, exact_batches, proxies_pair=None):
    aff, t = study.cfg["affinity"], study.trainer
    path = directory / f"{scope}-{step:06d}.jsonl"
    if path.exists():
        return read_jsonl(path)
    print(f"L0 {scope} {trajectory}@{step}: {len(policies)} policies", flush=True)
    started = time.monotonic()
    families = list(dict.fromkeys(f for w in policies.values() for f in w))
    if proxies_pair is not None:
        geo, txt = proxies_pair
    else:
        label = "" if trajectory == "REF5" else f"_{trajectory}_"
        geo, txt = study.fit_proxies(model, directory, step, label=label)

    def sample(observed, family, key, item, side):
        source = study.ssl_source if side == "B" else study.dev_ssl
        return t.draw_family(observed, family, key, item, source)

    meter = measure.Meter(t, model, families, eta=aff["virtual_sgd_lr"], seed=study.cfg["seed"],
                          min_rows=aff["min_common_rows"], geo=geo, txt=txt, sampler=sample)
    rows, observations, finite = [], [], []
    ckpt_hash = sha256(checkpoint)
    with measure.frozen_measurement(model):
        by_corpus = defaultdict(int)
        for entry in bank["batches"]:
            local = by_corpus[entry["corpus"]]
            by_corpus[entry["corpus"]] += 1
            if local >= batches:
                continue
            B = measure.bank_batch(study.ssl_source, entry, "B", meter.patch)
            V = measure.bank_batch(study.dev_ssl, entry, "V", meter.patch)
            full = proxies.clean_batch(study.dev_clean, [study.dev_clean.lookup[r["key"]]
                                       for r in entry["V"]], meter.patch) if geo or txt else None
            for draw in range(aff["mask_draws"]):
                populations = ("fallback_included", "common_eligible") if draw == 0 and \
                    local < exact_batches else ("fallback_included",)
                for population in populations:
                    meter.include_fallback = population == "fallback_included"
                    meta = {"trajectory": trajectory, "step": step, "checkpoint_sha256": ckpt_hash,
                            "batch": entry["batch"], "draw": draw, "corpus": entry["corpus"],
                            "population": population, "bank_sha256": bank["sha256"]}
                    obs, cache = meter.observe(meta, B, V, full)
                    observations.append(obs)
                    rows.extend(group_rows(obs, policies))
                    if cache is None or draw or local >= exact_batches:
                        continue
                    if population == "common_eligible":
                        continue
                    rows.extend(exact_rows(meter, obs, cache, policies, full))
                    if step in aff["same_batch_steps"] and local < aff["same_batch_batches"]:
                        finite.append(meter.finite_pairs(meta, cache, step_size=None,
                                                        track="same", mode="sgd"))
    write_jsonl(directory / f"{scope}-{step:06d}-observations.jsonl", observations)
    diagnostic = analysis.long_rows(observations, finite, families)
    write_parquet(directory / f"{scope}-{step:06d}-gram.parquet", diagnostic)
    study.charge(f"L0/{scope}/{trajectory}/{step}", time.monotonic() - started)
    write_jsonl(path, rows)
    return read_jsonl(path)


def leave_one_out(rows, core):
    """Re-index already measured parent updates as cross-only incoming TAG."""
    children = defaultdict(list)
    for name, weights in core.items():
        if len(weights) > 1:
            for dropped in weights:
                parent = families.candidate_id(tuple(f for f in weights if f != dropped))
                children[parent, dropped].append(name)
    return [row | {"kind": "exact_incoming", "group": child, "source_group": row["group"]}
            for row in rows if row["kind"] == "group_exact" and row["trajectory"] == "REF5"
            for child in children[row["group"], row["target"]]]


def priority(rows, core, *, trajectory="REF5"):
    by_step = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        if (row["population"] != "fallback_included" or row["group"] not in core
                or row.get("trajectory", trajectory) != trajectory):
            continue
        group, step = row["group"], row["step"]
        if row["kind"] == "group_first_order" and row["target"] == next(iter(core[group])):
            for key in ("mean_incoming", "worst_incoming", "GCS_mean", "GCR_mean", "norm"):
                val = row.get(key)
                if val is not None and np.isfinite(val):
                    by_step[group][key][step].append(float(val))
        if row["kind"] == "proxy_first_order":
            val = row.get("A_first_order")
            if val is not None and np.isfinite(val):
                by_step[group][f"A_{row['target']}"][step].append(float(val))
    table = [{"group": name, "size": len(weights), "families": list(weights),
              "mean_incoming": None, "worst_incoming": None,
              **{k: float(np.mean([np.mean(vals) for vals in steps.values()]))
                 for k, steps in by_step[name].items() if steps}}
             for name, weights in core.items()]
    return ranking.with_sensitivity(table)
