"""Candidate scoring (E_geo, E_probe, E_oracle), guardrails, paired cluster bootstrap & promotion.

Implements 04_SSL_SLP_MultiMask_Integration.md §5 and 05_Fast_Candidate_Selection_Protocol.md §7.5, §8:
- E_geo = 0.45 ln(JPE_hand/ref) + 0.25 ln(JPE_body/ref) + 0.20 ln(PA_hand/ref) + 0.10 ln(PA_body_ua/ref)
- Improvement % = 100 * (1 - exp(E_geo))
- Sensitivity checks: equal weights and hand-heavy weights
- Paired cluster bootstrap (2,000 resamples by broadcast/video, macro-averaged across corpora)
- Representation collapse guards & generation guardrails
- Multi-fidelity promotion protecting healthy J-only / C0 controls with diversity & rescue
- Rank transfer diagnostics (Spearman rho, Kendall tau)
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr

from ..data_and_masking.masking import rng_for
from .probe import PROBE_WEIGHTS

GEO_WEIGHTS = {
    "soke_dtw_jpe_hand": 0.45,
    "soke_dtw_jpe_body": 0.25,
    "soke_dtw_pa_jpe_hand": 0.20,
    "soke_dtw_pa_jpe_body_ua": 0.10,
}
GEO_WEIGHTS_EQUAL = {
    "soke_dtw_jpe_hand": 0.25,
    "soke_dtw_jpe_body": 0.25,
    "soke_dtw_pa_jpe_hand": 0.25,
    "soke_dtw_pa_jpe_body_ua": 0.25,
}
GEO_WEIGHTS_HAND_HEAVY = {
    "soke_dtw_jpe_hand": 0.55,
    "soke_dtw_jpe_body": 0.15,
    "soke_dtw_pa_jpe_hand": 0.25,
    "soke_dtw_pa_jpe_body_ua": 0.05,
}


def weighted_log_ratio(metrics: dict[str, float], reference: dict[str, float],
                       weights: dict[str, float]) -> float:
    """Compute sum_k w_k * ln(metrics[k] / reference[k]); fail closed on nonpositive/nonfinite."""
    vals = [float(metrics[k]) for k in weights]
    refs = [float(reference[k]) for k in weights]
    if not np.isfinite(vals).all() or not np.isfinite(refs).all():
        raise ValueError("Weighted log ratio requires finite candidate and reference metrics")
    if min(refs) <= 0.0 or min(vals) <= 0.0:
        raise ValueError(
            f"Weighted log ratio requires strictly positive metrics (vals={vals}, refs={refs})"
        )
    return float(np.dot(list(weights.values()), np.log(np.asarray(vals) / np.asarray(refs))))


def improvement_pct(log_score: float) -> float:
    """Positive % improvement corresponding to lower-is-better log ratio score."""
    return float(100.0 * (1.0 - math.exp(float(log_score))))


def e_geo(metrics: dict[str, float], reference: dict[str, float],
          weights: dict[str, float] = GEO_WEIGHTS) -> float:
    return weighted_log_ratio(metrics, reference, weights)


def e_probe(metrics: dict[str, float], reference: dict[str, float]) -> float:
    return weighted_log_ratio(metrics, reference, PROBE_WEIGHTS)


def e_final_semantic(geo_score: float, bleu: float, ref_bleu: float) -> float:
    """Optional secondary semantic-aware score after verified BT scorer is locked (04 §5)."""
    if bleu < 0 or ref_bleu < 0:
        raise ValueError("BLEU scores must be non-negative")
    return float(0.8 * geo_score - 0.2 * math.log((bleu + 1.0) / (ref_bleu + 1.0)))


def macro_e_geo(candidate_by_corpus: dict[str, dict[str, float]],
                reference_by_corpus: dict[str, dict[str, float]],
                weights: dict[str, float] = GEO_WEIGHTS) -> float:
    if set(candidate_by_corpus) != set(reference_by_corpus) or not candidate_by_corpus:
        raise ValueError("Multi-corpus macro E_geo requires identical nonempty corpora")
    return float(
        np.mean(
            [
                e_geo(candidate_by_corpus[c], reference_by_corpus[c], weights)
                for c in sorted(reference_by_corpus)
            ]
        )
    )


def clip_cluster_id(key: str) -> tuple[str, str]:
    """Cluster clips by source broadcast/video for paired cluster bootstrap (04 §5, 05 §8)."""
    if "/" in key:
        corpus, _, name = key.partition("/")
    else:
        corpus, name = "phoenix", key
    if corpus == "phoenix":
        # PHOENIX clip names share broadcast date+edition prefix before final clip counter.
        return corpus, name.rsplit("-", 1)[0]
    if corpus == "how2sign":
        stem = name[:-len("-rgb_front")] if name.endswith("-rgb_front") else name
        return corpus, stem.rsplit("_", 1)[0]
    return corpus, name


def paired_cluster_bootstrap(
    candidate_clips: dict[str, dict[str, float]],
    reference_clips: dict[str, dict[str, float]],
    weights: dict[str, float],
    *,
    seed: int = 17,
    draws: int = 2000,
    mode: str = "log",
) -> dict[str, Any]:
    """Paired cluster bootstrap (2,000 draws) macro-averaged across corpora."""
    if (
        not candidate_clips
        or set(candidate_clips) != set(reference_clips)
        or draws < 1
        or mode not in ("log", "raw")
    ):
        raise ValueError("Paired bootstrap requires equal nonempty clip IDs and positive draws")

    strata: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for key in sorted(candidate_clips):
        corpus, group = clip_cluster_id(key)
        strata[corpus][group].append(key)

    rng = rng_for(seed, "paired_cluster_bootstrap")
    metric_names = list(weights)
    w_vec = np.asarray(list(weights.values()), dtype=np.float64)

    corpus_draws = []
    corpus_point = []
    total_clusters = 0

    for corpus in sorted(strata):
        groups = strata[corpus]
        gkeys = sorted(groups)
        total_clusters += len(gkeys)
        masses = np.asarray([len(groups[g]) for g in gkeys], dtype=np.float64)
        arms = np.array(
            [
                [
                    [sum(float(rows[k][m]) for k in groups[g]) for m in metric_names]
                    for g in gkeys
                ]
                for rows in (candidate_clips, reference_clips)
            ],
            dtype=np.float64,
        )  # [2, G, M]
        if not np.isfinite(arms).all():
            raise ValueError("Nonfinite per-clip metrics in paired bootstrap")

        sample = rng.integers(len(gkeys), size=(draws, len(gkeys)))
        boot = arms[:, sample, :].sum(axis=2) / masses[sample].sum(axis=1)[None, :, None]
        overall = arms.sum(axis=1) / masses.sum()
        if mode == "log":
            if (boot <= 0).any() or (overall <= 0).any():
                raise ValueError("Nonpositive values encountered in log-ratio bootstrap")
            boot = np.log(boot)
            overall = np.log(overall)
        corpus_draws.append((boot[0] - boot[1]) @ w_vec)
        corpus_point.append(float((overall[0] - overall[1]) @ w_vec))

    estimate = np.mean(corpus_draws, axis=0)
    ci95 = np.quantile(estimate, [0.025, 0.975]).tolist()
    return {
        "delta": float(np.mean(corpus_point)),
        "ci95": [float(ci95[0]), float(ci95[1])],
        "draws": int(draws),
        "clusters": int(total_clusters),
        "clips": len(candidate_clips),
    }


def representation_guards(
    probe: dict[str, Any],
    reference_probe: dict[str, Any],
    random_probe: dict[str, Any] | None = None,
) -> list[str]:
    """Collapse & sanity guards at Rung A (04 §5, 05 §7.2)."""
    issues: list[str] = []
    for k, v in probe["metrics"].items():
        if not np.isfinite(v) or v <= 0:
            issues.append(f"nonfinite or nonpositive probe metric {k}={v}")
    if issues:
        return issues

    pos = probe["positions"]
    ref_pos = reference_probe["positions"]
    var = float(pos["variance"])
    rank = float(pos["effective_rank"])
    ref_var = float(ref_pos["variance"])
    ref_rank = float(ref_pos["effective_rank"])

    if not np.isfinite(var) or not np.isfinite(rank) or var <= 1e-9 or rank <= 1.0:
        issues.append(f"collapsed frozen teacher (variance={var:.3e}, rank={rank:.2f})")
        return issues

    # Low rank/variance alone does NOT reject unless probes are also worse than random encoder.
    low_geom = (var < 0.10 * max(ref_var, 1e-12)) or (rank < 0.25 * max(ref_rank, 1e-12))
    if low_geom and random_probe is not None:
        if e_probe(probe["metrics"], random_probe["metrics"]) > 0.0:
            issues.append("low teacher variance/rank AND worse physical probe than random encoder")
    return issues


def generation_guards(
    result: dict[str, Any],
    reference: dict[str, Any],
    shuffle_diag: dict[str, Any] | None = None,
    *,
    semantic: dict[str, float] | None = None,
    require_shared_duration: bool = False,
) -> list[str]:
    """Generation guardrails for Rung B/C/D promotion and final decision (04 §5, 05 §8)."""
    if set(result["per_clip"]) != set(reference["per_clip"]):
        raise ValueError("Compared generation records have different dev clip IDs")

    issues: list[str] = []
    m = result["metrics"]
    ref_m = reference["metrics"]

    for key in GEO_WEIGHTS:
        if not np.isfinite(m.get(key, float("nan"))) or m[key] <= 0:
            issues.append(f"invalid metric {key}={m.get(key)}")
    if issues:
        return issues

    for key in ("soke_dtw_jpe_hand", "soke_dtw_jpe_body"):
        if m[key] > 1.05 * ref_m[key]:
            issues.append(f"{key} ({m[key]:.3f}) degrades >5% vs reference ({ref_m[key]:.3f})")

    for key in ("speed_ratio", "accel_ratio"):
        val = float(m[key])
        if not (0.70 <= val <= 1.30):
            issues.append(f"{key}={val:.3f} outside [0.70, 1.30]")

    if require_shared_duration:
        for cid, row in result["per_clip"].items():
            if row["predicted_frames"] != reference["per_clip"][cid]["predicted_frames"]:
                raise ValueError(f"Clip {cid}: predicted_frames mismatch under shared duration head")

    if shuffle_diag is not None:
        if float(shuffle_diag.get("changed_caption_fraction", 0.0)) < 0.80:
            issues.append("caption derangement coverage below 80%")
        elif float(shuffle_diag["ci95"][0]) <= 0.0:
            issues.append(
                f"no statistically positive true-vs-shuffled caption advantage (ci95={shuffle_diag['ci95']})"
            )

    if semantic is not None and semantic.get("bleu") is not None and semantic.get("reference_bleu") is not None:
        if float(semantic["bleu"]) < float(semantic["reference_bleu"]) - 1.0:
            issues.append("internal BLEU-4 below reference - 1.0 noninferiority margin")

    return issues


def promote_candidates(
    rows: dict[str, dict[str, Any]],
    keep: int,
    protected: tuple[str, ...] | list[str] = ("J-only", "C0"),
    *,
    rescue: bool = True,
) -> list[str]:
    """Promote top passing candidates while protecting healthy baselines and structured diversity."""
    passing = sorted(
        (name for name, row in rows.items() if not row.get("issues")),
        key=lambda n: (float(rows[n]["score"]), n),
    )
    chosen: list[str] = [n for n in protected if n in passing]

    # Ensure at least one structured candidate (C*) if healthy and rescue enabled.
    structured = [n for n in passing if n not in chosen and n.startswith("C")]
    if rescue and structured and not any(n.startswith("C") for n in chosen):
        chosen.append(structured[0])

    cap = max(int(keep), len(chosen))
    for name in passing:
        if len(chosen) >= cap:
            break
        if name not in chosen:
            chosen.append(name)

    if rescue and passing:
        best = passing[0]
        remaining = [n for n in passing if n not in chosen]
        for name in remaining:
            ci = rows[name].get("paired_ci95")
            close = (float(rows[name]["score"]) - float(rows[best]["score"])) <= math.log(1.02)
            overlaps = ci is None or (float(ci[0]) <= float(rows[best]["score"]) <= float(ci[1]))
            if (name == "R-only" and name == best) or (close and overlaps and name.startswith("C")):
                chosen.append(name)
                break
    return chosen


def rank_transfer(proxy_scores: dict[str, float], full_scores: dict[str, float]) -> dict[str, Any]:
    """Spearman rho & Kendall tau between proxy ranking and downstream generation ranking."""
    common = sorted(set(proxy_scores) & set(full_scores))
    if len(common) < 3:
        return {"n": len(common), "spearman": None, "kendall": None}
    xs = [float(proxy_scores[k]) for k in common]
    ys = [float(full_scores[k]) for k in common]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"n": len(common), "spearman": None, "kendall": None}
    rho = spearmanr(xs, ys).statistic
    tau = kendalltau(xs, ys).statistic
    return {
        "n": len(common),
        "spearman": float(rho) if np.isfinite(rho) else None,
        "kendall": float(tau) if np.isfinite(tau) else None,
    }
