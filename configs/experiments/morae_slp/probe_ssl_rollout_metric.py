"""Test train-only rollout covariance on held-out sign-segment assignment.

Gloss identifies contrasting segments for evaluation. The metric is fitted to
paired motions only and never sees gloss identities as regression targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from configs.experiments.morae_slp.audit_segmental_caption_pairs import signer_map
from configs.experiments.morae_slp.diagnose_generation import group, normalized
from configs.experiments.morae_slp.prepare_receiver_oof import resample, retime
from configs.experiments.morae_slp.probe_shared_clock import sample
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci

HAND = slice(30, 120)
SIZE = 12
MODES = 3


def describe(pose, bounds):
    phase = (np.arange(SIZE) + .5) / SIZE
    start, end = bounds
    grid = np.clip(start + (end - start) * phase, 0., 1.) * (len(pose) - 1)
    frames = sample(pose, grid)
    dct = np.cos(np.pi * phase[:, None] * np.arange(MODES)[None, :])
    return (dct.T @ frames / SIZE).astype(np.float32).T.reshape(-1)


def records(words, bounds, reference, rollout):
    tokens = np.trim_zeros(np.asarray(words), trim="b")
    steps = np.asarray(bounds[:len(tokens) + 1])
    if len(steps) != len(tokens) + 1:
        raise ValueError("Gloss alignment is missing a span boundary")
    for j in range(1, len(tokens) - 1):
        start, end = steps[j : j + 2]
        if tokens[j] < 2 or end <= start:
            continue
        yield (tokens[j - 1], tokens[j], tokens[j + 1]), (float(start), float(end)), (
            describe(reference, (start, end)), describe(rollout, (start, end))
        )


def fit_metric(root, ridge, seed):
    fit = torch.load(root / "fit.pt", weights_only=True, mmap=True)
    residuals = []
    for words, edges, target, source in zip(fit["words"], fit["bounds"], fit["target"],
                                            fit["coarse"], strict=True):
        for _, _, (clean, generated) in records(words, edges, target.float().numpy(),
                                                source.float().numpy()):
            residuals.append((generated - clean).reshape(133, MODES)[HAND].ravel())
    errors = np.stack(residuals).astype(np.float64)
    covariance = np.cov(errors, rowvar=False)
    tau = ridge * np.trace(covariance) / len(covariance)
    spectrum, axes = np.linalg.eigh(covariance)
    inv = 1 / (spectrum.clip(0) + tau)
    # Keep the metric scales comparable when comparing the assignment margin.
    inv /= inv.mean()
    diagonal = 1 / (covariance.diagonal() + tau)
    rotation, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=covariance.shape))
    return {
        "euclidean": np.eye(len(covariance)),
        "diagonal": np.diag(diagonal / diagonal.mean()),
        "rollout_covariance": (axes * inv) @ axes.T,
        "reversed_spectrum": (axes * inv[::-1]) @ axes.T,
        "random_same_spectrum": (rotation * inv) @ rotation.T,
    }, len(errors)


def dev_segments(corpus, root, *, align=True):
    cfg = load_yaml(f"configs/data/{corpus}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train")
    dev = load_sign_smplx_split(cfg, "val")
    signs = signer_map(corpus, cfg, "val")
    seen = {normalized(row["text"]) for row in train.inputs}
    cached = torch.load(root / "dev.pt", weights_only=True, mmap=True)["v3"]
    metadata, clean, pred = [], [], []
    for i, words, edges in zip(cached["known_ids"], cached["known"]["words"], cached["bounds"],
                               strict=True):
        index = int(i)
        row = dev.inputs[index]
        if normalized(row["text"]) in seen:
            continue
        rollout = cached["source"][index].float().numpy()
        reference, bounds = resample(dev.targets[index]), edges.numpy()
        if align:
            reference, bounds = retime(rollout, reference, bounds)
        for tags, interval, (target, produced) in records(words, bounds, reference, rollout):
            start, end = interval
            metadata.append((row["name"], signs[row["name"]], tags,
                             (end - start) * len(dev.targets[index]), interval))
            clean.append(target)
            pred.append(produced)
    return metadata, np.stack(clean).reshape(-1, 133, MODES), np.stack(pred).reshape(-1, 133, MODES)


def pair_segments(meta, clean, seed, *, phase_tolerance=None, maximum=None):
    """Pair by signer, context, duration and proximal geometry only."""
    names, signer, tags, duration, interval = zip(*meta, strict=True)
    name, person, word, length = (np.array(names), np.array(signer), np.array(tags),
                                  np.log(np.asarray(duration)))
    rng = np.random.default_rng(seed)
    used = set()
    pairs = []
    midpoints = np.asarray(interval).mean(1)
    proximal = clean[:, :30].reshape(len(clean), -1)
    proximal = (proximal - proximal.mean(0)) / proximal.std(0).clip(.05)
    for i in rng.permutation(len(clean)):
        if name[i] in used:
            continue
        different_word = word[:, 1] != word[i, 1]
        near_length = np.abs(length - length[i]) < np.log(1.35)
        if phase_tolerance is not None:
            near_length &= np.abs(midpoints - midpoints[i]) <= phase_tolerance
        pool = np.flatnonzero((person == person[i]) & different_word & near_length & (name != name[i]))
        pool = np.array([j for j in pool if name[j] not in used], dtype=int)
        if not len(pool):
            continue
        matched_context = (word[pool][:, [0, 2]] == word[i, [0, 2]]).sum(1)
        distance = cdist(proximal[i : i + 1], proximal[pool], metric="sqeuclidean")[0]
        distance /= proximal.shape[1]
        best = np.lexsort((pool, distance, -matched_context))[0]
        j = pool[best]
        used.update((name[i], name[j]))
        pairs.append((i, j, int(matched_context[best])))
        if maximum is not None and len(pairs) == maximum:
            break
    return np.asarray(pairs, dtype=int)


def cosines(prediction, reference, metric):
    a = prediction @ metric
    b = reference @ metric
    mag_a = np.einsum("nd,nd->n", a, prediction)
    mag_b = np.einsum("nd,nd->n", b, reference)
    return np.einsum("nd,nd->n", a, reference) / np.sqrt((mag_a * mag_b).clip(1e-12))


def metrics_summary(values, reference, labels):
    gain = cluster_bootstrap_ci(values - reference, labels)
    correct = (values > 0).astype(float) + .5 * (values == 0)
    baseline_correct = (reference > 0).astype(float) + .5 * (reference == 0)
    rate_gain = cluster_bootstrap_ci(correct - baseline_correct, labels)
    return {"cosine": float(values.mean()), "correct": float(correct.mean()),
            "cosine_delta_vs_euclidean": list(gain[:3]),
            "correct_delta_vs_euclidean": list(rate_gain[:3])}


def evaluate(corpus, root, ridge, seed):
    metrics, n_fit = fit_metric(root, ridge, seed)
    meta, clean, generated = dev_segments(corpus, root)
    pairs = pair_segments(meta, clean, seed + 1)
    if not len(pairs):
        raise ValueError(f"{corpus} has no matched dev segment pairs")
    i, j, shared = pairs.T
    delta = clean[i] - clean[j]
    delta_hat = generated[i] - generated[j]
    hand, hand_hat = [x[:, HAND].reshape(len(pairs), -1).astype(np.float64)
                      for x in (delta, delta_hat)]
    upper, upper_hat = [x[:, :30].reshape(len(pairs), -1).astype(np.float64)
                        for x in (delta, delta_hat)]
    values = {key: cosines(hand_hat, hand, metric) for key, metric in metrics.items()}
    values["proximal_only_assignment"] = cosines(upper_hat, upper, np.eye(upper.shape[-1]))
    ids = [(meta[a][0], meta[b][0]) for a, b in zip(i, j, strict=True)]
    groups = [(group(corpus, a), group(corpus, b)) for a, b in ids]
    summaries = {}
    for subset, mask in (("all", shared >= 0), ("shared_neighbor", shared >= 1)):
        if not mask.any():
            continue
        # Both ends may share broadcast IDs across pairs. Report the wider CI
        # from clustering on each end, ordered by broadcast identifier.
        labels = [[fn(*row) for row, use in zip(groups, mask, strict=True) if use]
                  for fn in (min, max)]
        anchor = values["euclidean"][mask]
        scores = {}
        for key, value in values.items():
            a, b = (metrics_summary(value[mask], anchor, x) for x in labels)
            for stat in ("cosine_delta_vs_euclidean", "correct_delta_vs_euclidean"):
                a[stat] = [a[stat][0], min(a[stat][1], b[stat][1]), max(a[stat][2], b[stat][2])]
            scores[key] = a
        summaries[subset] = {"pairs": int(mask.sum()), "metrics": scores}
    return {
        "fit_windows": n_fit,
        "dev_windows": len(meta),
        "summary": summaries,
        "pairs": [
            {"clips": pair, "segment_words": [list(map(int, meta[a][2])), list(map(int, meta[b][2]))],
             "shared_neighbor_count": int(overlap)}
            for (a, b, overlap), pair in zip(pairs, ids, strict=True)
        ],
        "per_pair": {key: val.tolist() for key, val in values.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", choices=("phoenix", "csl"), nargs="+", default=["phoenix", "csl"])
    parser.add_argument("--root", type=Path, default=Path("outputs/morae_slp/receiver_oof"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=431)
    args = parser.parse_args()
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be positive and finite")
    torch.set_num_threads(1)
    result = {"ridge_trace_scale": args.ridge, "seed": args.seed, "corpora": {}}
    for corpus in args.corpora:
        result["corpora"][corpus] = evaluate(corpus, args.root / corpus, args.ridge, args.seed)
        print(corpus, result["corpora"][corpus]["summary"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
