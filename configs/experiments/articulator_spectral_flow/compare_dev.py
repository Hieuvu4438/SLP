"""Paired SOKE geometry, motion dynamics and semantics on the same dev clips."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from methods.articulator_spectral_flow.method import BENCHMARK_DATASETS, LANGUAGES
from methods.articulator_spectral_flow.representation import PoseCodec, load_hand_offset
from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split, load_stats
from slp.evaluation.metrics import soke_protocol_scores
from slp.evaluation.smplx_fk import smplx_dir

from .measure_motion import motions


def index_unique(names):
    result = {name.replace("/", "__"): i for i, name in enumerate(names)}
    if len(result) != len(names):
        raise ValueError("clip IDs are ambiguous after archive-key normalization")
    return result


def read_archive(path, expected, allow_subset):
    with np.load(path, allow_pickle=False) as archive:
        keys = index_unique(archive.files)
        extra = keys.keys() - expected
        missing = expected - keys.keys()
        if extra or (missing and not allow_subset) or not keys:
            raise ValueError(f"{path}: {len(missing)} missing, {len(extra)} unknown or foreign dev IDs")
        values = {key: archive[archive.files[i]] for key, i in keys.items()}
    for key, pose in values.items():
        if (pose.ndim != 2 or pose.shape[1] != 133 or len(pose) < 2
                or not np.issubdtype(pose.dtype, np.floating) or not np.isfinite(pose).all()):
            raise ValueError(f"{path}: invalid normalized pose for {key}, shape={pose.shape}")
    return values


def paired_difference(candidate, baseline, draws, *, unit='clip'):
    candidate, baseline = np.asarray(candidate, dtype=float), np.asarray(baseline, dtype=float)
    if candidate.shape != baseline.shape or candidate.ndim != 1 or not len(candidate):
        raise ValueError("paired scores must have the same non-empty one-dimensional shape")
    delta = candidate - baseline
    if not np.isfinite(delta).all():
        raise ValueError("paired score deltas must be finite")
    return {"mean": float(delta.mean()),
            f"ci95_{unit}_bootstrap": np.quantile(delta[draws].mean(axis=1), (.025, .975)).tolist()}


def reciprocal_effects(scores, baseline, *, higher_is_better):
    """Compare how the score changes under the same caption swap in every arm."""
    suffix = "_swap"
    scale = .5 if higher_is_better else -1.
    deltas = {
        name: scale * (np.asarray(values, dtype=float) - np.asarray(scores[name + suffix], dtype=float))
        for name, values in scores.items() if not name.endswith(suffix) and name + suffix in scores
    }
    if baseline not in deltas:
        return {}
    base = deltas[baseline]
    draws = np.random.default_rng(11).integers(len(base), size=(5000, len(base)))
    zero = np.zeros_like(base)
    return {
        "pairs": len(base),
        "effect": {name: paired_difference(values, zero, draws, unit="pair")
                   for name, values in deltas.items()},
        "delta_vs_baseline": {name: paired_difference(values, base, draws, unit="pair")
                              for name, values in deltas.items() if name != baseline},
    }


def geometry(predictions, targets):
    scores = soke_protocol_scores(predictions, targets, path_normalized=True)
    result = {}
    for ending in ("", "_per_step"):
        for metric in ("jpe", "pa"):
            result[f"{metric}_body{ending}"] = scores[f"{metric}_body{ending}"]
            result[f"{metric}_hand{ending}"] = (
                scores[f"{metric}_lhand{ending}"] + scores[f"{metric}_rhand{ending}"]
            ) / 2
        result[f"pa_body_ua{ending}"] = scores[f"pa_body_ua{ending}"]
    return result


def intervention_pairs(path, names):
    payload = json.loads(path.read_text())
    indices = index_unique(names)
    roles = {}
    for source, target in payload["caption_roles"]:
        source = source.replace("/", "__")
        target = target.replace("/", "__")
        if source == target or source in roles:
            raise ValueError("intervention pairs need one distinct caption swap per clip")
        roles[source] = target
    if roles.keys() != indices.keys() or any(roles.get(target) != source for source, target in roles.items()):
        raise ValueError("intervention pairs must be reciprocal and cover the entire comparison cohort")
    return [(indices[source], indices[target]) for source, target in roles.items() if source < target]


def caption_scores(dataset, checkpoint, inputs, targets, archives, intervention, architecture):
    from configs.experiments.morae_slp.score_completion_bt import assignment, caption_pairs
    from scripts import train_backtranslator as bt

    lang = {"phoenix_smplx": "de_DE", "csl_smplx": "zh_CN", "how2sign_smplx_soke": "en_XX"}[dataset]
    bt.BLEU_TOK = "zh" if lang == "zh_CN" else "13a"
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = bt.MBartBT(lang=lang) if architecture == "mbart" else bt.QwenBT()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.cuda().eval()
    names = [row["name"] for row in inputs]
    pairs = (caption_pairs(inputs, targets) if intervention is None
             else intervention_pairs(intervention, names))
    texts = [row["text"] for row in inputs]
    variants = {"fit": targets, "static_normalized_zero": [np.zeros_like(x) for x in targets],
                "reversed_fit": [x[::-1].copy() for x in targets], **archives}
    metrics = {}
    for name, samples in variants.items():
        result = bt.evaluate(model, list(zip(names, texts, samples, strict=True)), "cuda")
        result.pop("examples")
        result["assignment"] = assignment(model, samples, texts, pairs) if pairs else None
        metrics[name] = result
    return {"checkpoint": str(checkpoint), "architecture": architecture, "pairs": [[names[i], names[j]] for i, j in pairs],
            "metrics": metrics}


BAND_MOTION = ("wrist_low_rms", "finger_low_rms", "wrist_high_rms", "finger_high_rms")


def band_motion(values):
    """Clip-mean RMS of centered physical rotation columns, averaged per part."""
    return {name: float(v) for name, v in zip(BAND_MOTION, values[:, 5:9].mean(0), strict=True)}


def compare(dataset, archives, out, *, allow_subset=False, fast=False,
            backtranslator=None, intervention=None, bt_architecture="mbart"):
    torch.set_num_threads(1)
    cfg = compose("articulator_spectral_flow", dataset, [])
    split = load_sign_smplx_split(cfg, "val")
    ids = index_unique([row["name"] for row in split.inputs])
    variants = {tag: read_archive(path, ids.keys(), allow_subset) for tag, path in archives.items()}
    first = next(iter(variants))
    cohort = set(variants[first])
    if any(values.keys() != cohort for values in variants.values()):
        raise ValueError("all variants must predict exactly the same dev clips")
    keys = [name for name in ids if name in cohort]
    targets = [split.targets[ids[key]] for key in keys]
    predictions = {tag: [by_id[key] for key in keys] for tag, by_id in variants.items()}
    rows = [split.inputs[ids[key]] for key in keys]
    fps = LANGUAGES[cfg["data"]["source"]][1]
    codec = PoseCodec(*load_stats(cfg["data"]["stats"]), load_hand_offset(smplx_dir()))
    summary = {"data": dataset, "split": "val", "n": len(keys), "official_dev_n": len(ids),
               "clip_ids_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
               "clip_ids": keys, "inputs": {tag: str(path) for tag, path in archives.items()},
               "fps_assumed": fps, "baseline": first, "motion": {}}
    ref = np.stack([motions(codec, pose, fps) for pose in targets])
    summary["fit_motion"] = {"length_mean": float(ref[:, 0].mean()),
                             "wrist_speed": float(ref[:, 1].mean()),
                             "finger_speed": float(ref[:, 2].mean()),
                             "wrist_high_power": float(np.median(ref[:, 3])),
                             "finger_high_power": float(np.median(ref[:, 4])), **band_motion(ref)}
    draws = np.random.default_rng(11).integers(len(keys), size=(5000, len(keys)))
    motion_values = {name: np.stack([motions(codec, pose, fps) for pose in samples])
                     for name, samples in predictions.items()}
    wrist_speed, finger_speed = ref[:, 1:3].mean(0)
    for name, values in motion_values.items():
        summary["motion"][name] = {
            "length_mae": float(np.abs(values[:, 0] - ref[:, 0]).mean()),
            "wrist_speed_ratio": float(values[:, 1].mean() / wrist_speed) if wrist_speed > 0 else None,
            "finger_speed_ratio": float(values[:, 2].mean() / finger_speed) if finger_speed > 0 else None,
            "wrist_high_power": float(np.median(values[:, 3])),
            "finger_high_power": float(np.median(values[:, 4])),
            **band_motion(values),
        }
    summary["band_rms_delta_vs_fit"] = {
        name: {metric: paired_difference(values[:, i], ref[:, i], draws)
               for i, metric in enumerate(BAND_MOTION, 5)}
        for name, values in motion_values.items()
    }
    if not fast:
        measures = {name: geometry(samples, targets) for name, samples in predictions.items()}
        summary["geometry"] = {name: {metric: float(values.mean()) for metric, values in result.items()}
                               for name, result in measures.items()}
        summary["geometry_delta"] = {
            name: {metric: paired_difference(values, measures[first][metric], draws)
                   for metric, values in result.items()}
            for name, result in measures.items() if name != first
        }
        if intervention is not None:
            pairs = np.asarray(intervention_pairs(intervention, keys))
            pair_draws = np.random.default_rng(11).integers(len(pairs), size=(5000, len(pairs)))
            summary["geometry_reciprocal_delta"] = {
                name: {metric: paired_difference(values[pairs].mean(1),
                                                  measures[first][metric][pairs].mean(1),
                                                  pair_draws, unit="pair")
                       for metric, values in result.items()}
                for name, result in measures.items() if name != first
            }
            summary["geometry_caption_effect"] = {
                metric: reciprocal_effects({name: result[metric][pairs].mean(1)
                                             for name, result in measures.items()},
                                            first, higher_is_better=False)
                for metric in measures[first]
            }
    if backtranslator is not None:
        summary["back_translation"] = caption_scores(
            dataset, backtranslator, rows, targets, predictions, intervention, bt_architecture,
        )
        results = summary["back_translation"]["metrics"]
        if results[first]["assignment"] is not None:
            base = results[first]["assignment"]["gaps"]
            draws = np.random.default_rng(11).integers(len(base), size=(5000, len(base)))
            summary["back_translation"]["assignment_delta"] = {
                name: paired_difference(result["assignment"]["gaps"], base, draws)
                for name, result in results.items() if name != first
            }
            if intervention is not None:
                summary["back_translation"]["caption_effect"] = reciprocal_effects(
                    {name: results[name]["assignment"]["gaps"] for name in predictions},
                    first, higher_is_better=True,
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=BENCHMARK_DATASETS, default="phoenix_smplx")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-subset", action="store_true", help="allow a shared dev subset for pilots")
    parser.add_argument("--fast", action="store_true", help="skip SOKE geometry rescoring")
    parser.add_argument("--backtranslator", type=Path)
    parser.add_argument("--bt-architecture", choices=["mbart", "qwen"], default="mbart")
    parser.add_argument("--intervention", type=Path, help="score the exact caption swaps in intervention.json")
    parser.add_argument("archives", nargs="+", help="label=predictions.npz, baseline first")
    args = parser.parse_args()
    pairs = [arg.split("=", 1) for arg in args.archives]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error("archives require label=predictions.npz")
    names = [name for name, _ in pairs]
    if len(names) != len(set(names)) or set(names) & {"fit", "static_normalized_zero", "reversed_fit"}:
        parser.error("archive labels must be unique and may not name a reference control")
    if args.intervention and not args.backtranslator:
        parser.error("--intervention requires --backtranslator")
    compare(args.data, {name: Path(path) for name, path in pairs}, args.out,
            allow_subset=args.allow_subset, fast=args.fast, backtranslator=args.backtranslator,
            intervention=args.intervention, bt_architecture=args.bt_architecture)
    print(args.out)


if __name__ == "__main__":
    main()
