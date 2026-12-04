"""Separate amplitude mismatch from temporal-form mismatch on fixed dev predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from methods.articulator_spectral_flow.method import BENCHMARK_DATASETS, LANGUAGES
from methods.articulator_spectral_flow.representation import PoseCodec, load_hand_offset
from methods.articulator_spectral_flow.spectral import SpectralGrid
from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split, load_stats
from slp.evaluation.smplx_fk import smplx_dir

from .compare_dev import index_unique, paired_difference, read_archive

PARTS = {"wrist": slice(48, 60), "finger": slice(60, 240)}


def resample_progress(values, steps):
    """Linearly resample complete clips in normalized progress, with no time warping."""
    positions = np.linspace(0, len(values) - 1, steps)
    start = positions.astype(int)
    end = np.minimum(start + 1, len(values) - 1)
    phase = (positions - start).astype(values.dtype)[:, None]
    return values[start] + phase * (values[end] - values[start])


def centered_bands(codec, pose, fps, steps):
    packed = torch.from_numpy(np.ascontiguousarray(pose))
    x = codec.physical_columns(packed)[None, :, :240]
    x = x - x.mean(dim=1, keepdim=True)
    grid = SpectralGrid(torch.tensor([len(pose)]), len(pose), torch.tensor([fps]), 3.0)
    _, high = grid.split(x)
    return {name: resample_progress(series[0].numpy(), steps)
            for name, series in (("low", x - high), ("high", high))}


def cosine_at_common_window(pred, ref, radius):
    """Give every candidate lag the same fit frames and number of terms."""
    edge = len(ref) - radius
    gold = ref[radius:edge]
    aligned = np.stack([pred[radius + lag: edge + lag] for lag in range(-radius, radius + 1)])
    gold = gold - gold.mean(0, keepdims=True)
    aligned = aligned - aligned.mean(1, keepdims=True)
    dots = np.einsum("kij,ij->k", aligned, gold)
    den = np.linalg.norm(aligned, axis=(1, 2)) * np.linalg.norm(gold)
    if den[radius] < 1e-8:
        return None, None, None
    cosines = np.divide(dots, den, out=np.full_like(dots, -np.inf), where=den >= 1e-8)
    # Prefer the smallest shift in a numerical tie so a static phase response is not an event.
    best = int(min(np.flatnonzero(cosines >= cosines.max() - 1e-7), key=lambda i: abs(i - radius)))
    return float(cosines[radius]), float(cosines[best]), (best - radius) / (len(ref) - 1)


def envelope_stats(pred, ref, lag_radius):
    """Compare when motion occurs, independently of rotation direction and total amplitude."""
    x = np.sqrt(np.mean(np.diff(pred, axis=0)**2, axis=-1))
    y = np.sqrt(np.mean(np.diff(ref, axis=0)**2, axis=-1))
    if min(x.sum(), y.sum()) <= 1e-8:
        return {"envelope_w1_progress": None, "envelope_zero_shift_cos": None,
                "envelope_best_shift_cos": None}
    # Discrete 1-Wasserstein distance on an equally spaced progression grid.
    distance = np.abs(np.cumsum(x / x.sum()) - np.cumsum(y / y.sum())).mean()
    # A symmetric five-frame smoother reduces sensitivity to a single derivative spike.
    taper = np.array([1, 2, 3, 2, 1], dtype=x.dtype) / 9
    xs = np.convolve(x, taper, mode="same")
    ys = np.convolve(y, taper, mode="same")
    unshifted, best, _ = cosine_at_common_window(xs[:, None], ys[:, None], lag_radius)
    return {"envelope_w1_progress": float(distance), "envelope_zero_shift_cos": unshifted,
            "envelope_best_shift_cos": best}


def form_stats(pred, ref, lag_radius):
    """Use a squared-error identity to distinguish scale mismatch from direction."""
    x = pred - pred.mean(0, keepdims=True)
    y = ref - ref.mean(0, keepdims=True)
    a, b = float(np.sqrt(np.mean(x**2))), float(np.sqrt(np.mean(y**2)))
    total = float(np.mean((x - y)**2))
    amplitude = (a - b)**2
    form = max(0.0, total - amplitude)
    direction_cos = float(np.clip(np.mean(x * y) / (a * b), -1, 1)) if a * b > 1e-10 else None
    restored_mse = 2 * b**2 * (1 - direction_cos) if direction_cos is not None else None
    zero_lag, best_lag, best_shift = cosine_at_common_window(x, y, lag_radius)
    return {"pred_rms": a, "fit_rms": b, "mse": total, "amplitude_mse": amplitude,
            "form_mse": form, "form_cosine": direction_cos, "fit_rms_mse": restored_mse,
            "fit_rms_mse_delta": restored_mse - total if restored_mse is not None else None,
            "zero_shift_cos": zero_lag, "best_shift_cos": best_lag,
            "best_shift_progress": best_shift, **envelope_stats(x, y, lag_radius)}


def summarize(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    valid = [r for r in rows if r["best_shift_progress"] is not None]
    result["defined_shift_clips"] = len(valid)
    result["mean_abs_best_shift_progress"] = (
        float(np.mean([abs(r["best_shift_progress"]) for r in valid])) if valid else None
    )
    result["mean_best_shift_gain"] = (
        float(np.mean([r["best_shift_cos"] - r["zero_shift_cos"] for r in valid])) if valid else None
    )
    # Fraction of cohort squared error, not an average of per-clip ratios.
    result["amplitude_error_fraction"] = (
        result["amplitude_mse"] / result["mse"] if result["mse"] > 0 else None
    )
    return result


def compare(dataset, paths, output, steps, lag_window):
    cfg = compose("articulator_spectral_flow", dataset, [])
    ds = load_sign_smplx_split(cfg, "val")
    ids = index_unique([row["name"] for row in ds.inputs])
    archives = {label: read_archive(path, ids.keys(), False) for label, path in paths.items()}
    fps = LANGUAGES[cfg["data"]["source"]][1]
    codec = PoseCodec(*load_stats(cfg["data"]["stats"]), load_hand_offset(smplx_dir()))
    radius = round(lag_window * (steps - 1))
    per_model = {name: {f"{p}_{b}": [] for p in PARTS for b in ("low", "high")} for name in archives}
    for key, index in ids.items():
        gold = centered_bands(codec, ds.targets[index], fps, steps)
        for name, samples in archives.items():
            predicted = centered_bands(codec, samples[key], fps, steps)
            for part, selected in PARTS.items():
                for band in ("low", "high"):
                    stats = form_stats(predicted[band][:, selected], gold[band][:, selected], radius)
                    per_model[name][f"{part}_{band}"].append(stats)
    baseline = next(iter(archives))
    draws = np.random.default_rng(11).integers(len(ids), size=(5000, len(ids)))
    scores = {name: {group: summarize(rows) for group, rows in model.items()}
              for name, model in per_model.items()}
    deltas = {}
    for name, model in per_model.items():
        if name == baseline:
            continue
        deltas[name] = {}
        for group, rows in model.items():
            base = per_model[baseline][group]
            deltas[name][group] = {
                metric: paired_difference([row[metric] for row in rows],
                                          [row[metric] for row in base], draws)
                for metric in ("mse", "amplitude_mse", "form_mse")
            }
    result = {"dataset": dataset, "split": "val", "n": len(ids), "fps_assumed": fps,
              "band_cutoff_hz": 3.0, "progress_grid": steps, "max_shift_progress": radius / (steps - 1),
              "archives": {name: str(path) for name, path in paths.items()}, "baseline": baseline,
              "mean": scores, "paired_delta": deltas}
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=BENCHMARK_DATASETS, default="phoenix_smplx")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--lag-window", type=float, default=.10)
    parser.add_argument("archives", nargs="+", help="label=predictions.npz, baseline first")
    args = parser.parse_args()
    if args.steps < 8 or not 0 <= args.lag_window <= .2:
        parser.error("steps must be >= 8 and lag-window must be between 0 and .2")
    pairs = [entry.split("=", 1) for entry in args.archives]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error("archives require label=predictions.npz")
    paths = {name: Path(path) for name, path in pairs}
    if len(paths) != len(pairs):
        parser.error("archive labels must be unique")
    torch.set_num_threads(1)
    compare(args.data, paths, args.out, args.steps, args.lag_window)


if __name__ == "__main__":
    main()
