"""Selection from fixed validation IDs with matched noise and paired uncertainty."""

from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau, spearmanr

from .evaluate import BODY, GEO, HAND
from .masks import rng_for
from .probe import PROBE_WEIGHTS

def weighted_log(metrics, reference, weights):
    values, baseline = ([float(m[k]) for k in weights] for m in (metrics, reference))
    if not np.isfinite([values, baseline]).all() or min(baseline) <= 0 or min(values) <= 0:
        raise ValueError("Weighted log score requires positive finite candidate and reference metrics")
    return float(np.dot(list(weights.values()), np.log(np.asarray(values) / baseline)))


def macro_geo(candidate, reference):
    test = candidate["corpus_metrics"]
    ref = reference["corpus_metrics"]
    if set(test) != set(ref):
        raise ValueError("Expected identical corpora")
    return float(np.mean([weighted_log(test[name], ref[name], GEO) for name in sorted(ref)]))


def cluster(key):
    corpus, _, name = key.partition("/")
    if corpus == "phoenix":
        # PHOENIX examples are distinguished by repeatable broadcast prefix (date + edition).
        return corpus, name.rsplit("-", 1)[0]
    if corpus == "how2sign":
        stem = name[:-len("-rgb_front")] if name.endswith("-rgb_front") else name
        return corpus, stem.rsplit("_", 1)[0]
    return corpus, name


def paired_delta(candidate, reference, weights, *, seed, draws=2000,
                 score="log"):
    """Resample paired clusters within corpus and macro-average corpus effects."""
    if (not candidate or set(candidate) != set(reference) or draws < 1
            or score not in {"log", "raw"}):
        raise ValueError("Expected equal nonempty clip IDs and positive bootstrap budget")
    strata = defaultdict(lambda: defaultdict(list))
    for key in sorted(candidate):
        corpus, group = cluster(key)
        strata[corpus][group].append(key)
    rng = rng_for(seed, "bootstrap")
    by_corpus = []
    totals = []
    for groups in strata.values():
        keys = sorted(groups)
        masses = np.asarray([len(groups[group]) for group in keys])
        arms = np.array([[[sum(float(rows[key][metric]) for key in groups[group])
                           for metric in weights] for group in keys]
                         for rows in (candidate, reference)])
        if not np.isfinite(arms).all():
            raise ValueError("Nonfinite paired observations")
        sample = rng.integers(len(keys), size=(draws, len(keys)))
        boot = arms[:, sample, :].sum(2) / masses[sample].sum(1)[None, :, None]
        overall = arms.sum(1) / masses.sum()
        if score == "log":
            if (boot <= 0).any() or (overall <= 0).any():
                raise ValueError("Nonpositive bootstrap input for log ratios")
            boot, overall = np.log(boot), np.log(overall)
        weight = list(weights.values())
        by_corpus.append((boot[0] - boot[1]) @ weight)
        totals.append(float((overall[0] - overall[1]) @ weight))
    estimate = np.mean(by_corpus, axis=0)
    return dict(delta=float(np.mean(totals)), ci95=np.quantile(estimate, [.025, .975]).tolist(),
                draws=draws, clusters=sum(map(len, strata.values())))


def representation_guards(probe, reference, random):
    p, r = probe["positions"], reference["positions"]
    variance = np.mean([v["variance"] for v in p.values()])
    base_var = np.mean([v["variance"] for v in r.values()])
    rank = np.mean([v["effective_rank"] for v in p.values()])
    base_rank = np.mean([v["effective_rank"] for v in r.values()])
    if variance <= 1e-9 or rank <= 1. or not np.isfinite([variance, rank]).all():
        return ["collapsed frozen teacher"]
    if (variance < .10 * base_var or rank < .25 * base_rank) and weighted_log(
        probe["metrics"], random["metrics"], PROBE_WEIGHTS
    ) > 0:
        return ["low representation variance/rank and worse probe than random"]
    return []


def generation_guards(result, reference, shuffle_gap, *, semantic=None):
    if set(result["per_clip"]) != set(reference["per_clip"]):
        raise ValueError("Compared generation records have different development IDs")
    issues = []
    for corpus, row in result["corpus_metrics"].items():
        baseline = reference["corpus_metrics"][corpus]
        for key in (BODY, HAND):
            if row[key] > 1.05 * baseline[key]:
                issues.append(f"{corpus} {key} exceeds J baseline by >5%")
    for key in ("speed_ratio", "accel_ratio"):
        if not .70 <= result[key] <= 1.30:
            issues.append(f"{key} outside [.70,1.30]")
    for key, row in result["per_clip"].items():
        if row["predicted_frames"] != reference["per_clip"][key]["predicted_frames"]:
            raise ValueError("Predicted duration is not identical under the shared LENGTH head")
    if shuffle_gap is None or shuffle_gap["changed_caption_fraction"] < .8:
        issues.append("caption derangement coverage below 80%")
    elif shuffle_gap["ci95"][0] <= 0:
        issues.append("no paired positive true-caption advantage")
    if semantic is not None and semantic["bleu"] < semantic["reference_bleu"] - 1.:
        issues.append("internal BLEU below noninferiority margin")
    return issues


def promotion(rows, keep, protected, *, rescue=False):
    """Protect healthy controls and optionally add one diverse, close or single-metric arm."""
    valid = sorted((name for name in rows if not rows[name]["issues"]),
                   key=lambda name: (rows[name]["score"], name))
    chosen = [name for name in protected if name in valid]
    # Prefer a structured policy in the finalists even if random is a necessary extra arm.
    structured = [n for n in valid if n not in chosen and n.startswith("C")]
    if rescue and structured and not any(n.startswith("C") for n in chosen):
        chosen.append(structured[0])
    for name in valid:
        if len(chosen) >= max(keep, len(protected)):
            break
        if name not in chosen:
            chosen.append(name)
    if rescue and chosen:
        remaining = [n for n in valid if n not in chosen]
        best = valid[0]
        for n in remaining:
            interval = rows[n].get("paired_ci95")
            close = rows[n]["score"] - rows[best]["score"] <= np.log(1.02)
            broad = interval is None or interval[0] <= rows[best]["score"] <= interval[1]
            # Keep a strong random arm even if a protected reference occupies its nominal slot.
            if (n == "R-only" and n == best) or (close and broad and n.startswith("C")):
                chosen.append(n)
                break
    return chosen


def rank_transfer(proxy, actual):
    common = sorted(set(proxy) & set(actual))
    if len(common) < 3:
        return {"n": len(common), "spearman": None, "kendall": None}
    x, y = [{k: v[k] for k in common} for v in (proxy, actual)]
    if len(set(x.values())) < 2 or len(set(y.values())) < 2:
        return {"n": len(common), "spearman": None, "kendall": None}
    return {"n": len(common), "spearman": float(spearmanr(list(x.values()), list(y.values())).statistic),
            "kendall": float(kendalltau(list(x.values()), list(y.values())).statistic)}
