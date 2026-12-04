"""Measure part-wise bandwidth on uncropped, locally packed SOKE fittings."""

import argparse
import csv
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch, stft
from scipy.spatial.transform import Rotation

from slp.data.sign_smplx import LOADERS, SOKE_BAD_HOW2SIGN_IDS
from slp.evaluation.smplx_fk import smplx_dir

DATASETS = {"phoenix": ("Phoenix_2014T", 25), "csl": ("CSL-Daily", 30),
            "how2sign": ("How2Sign", None)}
PARTS = ("torso", "head", "arm_L", "arm_R", "wrist_L", "wrist_R",
         "fingers_L", "fingers_R", "jaw", "expression")
CUTOFFS = (2, 3, 5, 8)


def part_arrays(clip):
    body = clip["smplx_body_pose"].reshape(-1, 21, 3)
    return {
        "torso": body[:, [2, 5, 8]], "head": body[:, [11, 14]],
        "arm_L": body[:, [12, 15, 17]], "arm_R": body[:, [13, 16, 18]],
        "wrist_L": body[:, [19]], "wrist_R": body[:, [20]],
        "fingers_L": clip["smplx_lhand_pose"].reshape(-1, 15, 3),
        "fingers_R": clip["smplx_rhand_pose"].reshape(-1, 15, 3),
        "jaw": clip["smplx_jaw_pose"].reshape(-1, 1, 3),
        "expression": clip["smplx_expr"],
    }


def signals(clip, fps, hand_mean):
    for part, values in part_arrays(clip).items():
        frames = len(values)
        if part == "expression":
            yield part, values, fps * np.diff(values, axis=0)
            continue
        rotations = Rotation.from_rotvec((values + hand_mean.get(part, 0)).reshape(-1, 3))
        joints = values.shape[1]
        matrices = rotations.as_matrix().reshape(frames, joints, 3, 3)
        delta = rotations[:-joints].inv() * rotations[joints:]
        yield (part, matrices[..., :2].reshape(frames, -1),
               fps * delta.as_rotvec().reshape(frames - 1, -1))


def spectrum(x, fps):
    samples = round(2 * fps)
    if len(x) < samples:
        return None
    freqs, power = welch(x, fs=fps, nperseg=samples, axis=0, detrend="constant")
    return freqs, power.reshape(len(freqs), -1).mean(axis=1)


def summarize_spectrum(freqs, power, cap):
    # Bins lie at multiples of 0.5 Hz. Exclude DC and bound by the common cap.
    support = (freqs > 0) & (freqs <= cap)
    freqs, power = freqs[support], power[support]
    total = power.sum()
    if total <= 1e-12:
        return None
    cumulative = np.cumsum(power) / total
    result = {"f50": np.interp(.50, np.r_[0, cumulative], np.r_[0, freqs]),
              "f90": np.interp(.90, np.r_[0, cumulative], np.r_[0, freqs])}
    result.update({f"gt{cut}": power[freqs > cut].sum() / total for cut in CUTOFFS})
    return result


def samples_for(dataset, root, split, limit, rng):
    folder, fps = DATASETS[dataset]
    source = root / folder
    rows = LOADERS[dataset](source, split)
    times = {}
    if dataset == "how2sign":
        path = source / split / "re_aligned" / f"how2sign_realigned_{split}_preprocessed_fps.csv"
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                duration = row.get("DURATION") or (
                    float(row["END_REALIGNED"]) - float(row["START_REALIGNED"]))
                times[row["SENTENCE_NAME"]] = float(duration)
    rows = [row for row in rows if dataset != "how2sign" or row[0]["name"] not in SOKE_BAD_HOW2SIGN_IDS]
    if limit and limit < len(rows):
        rows = [rows[i] for i in sorted(rng.choice(len(rows), limit, replace=False))]
    print(dataset, split, len(rows), flush=True)
    for meta, path, hz in rows:
        with path.open("rb") as handle:
            clip = pickle.load(handle)
        name = meta["name"]
        # Phoenix grouping uses original broadcast identifier, not signer identity.
        group = name.rsplit("-", 1)[0] if dataset == "phoenix" else name.split("_")[0]
        yield name, group, clip, hz or fps, times.get(name)


def run(args):
    rng = np.random.default_rng(20261130)
    with np.load(args.rig) as rig:
        hand_mean = {"fingers_L": rig["hands_meanl"].reshape(15, 3),
                     "fingers_R": rig["hands_meanr"].reshape(15, 3)}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.csv").open("w", newline="") as clips, (
            args.out / "spectra.csv").open("w", newline="") as spectra:
        coverage = csv.writer(clips)
        coverage.writerow(["dataset", "split", "id", "group", "fps", "frames", "duration_ratio",
                           "eligible", "usable"])
        fields = ["dataset", "split", "id", "group", "part", "signal", "cap",
                  "f50", "f90", *(f"gt{cut}" for cut in CUTOFFS), "rms_vel", "impulse_fraction",
                  *(f"p{k / 2:g}" for k in range(1, 21))]
        metrics = csv.DictWriter(spectra, fieldnames=fields)
        metrics.writeheader()
        for dataset in args.datasets:
            for split in args.splits:
                example = None
                for name, group, clip, fps, duration in samples_for(dataset, args.root, split, args.limit, rng):
                    frames = len(clip["smplx_body_pose"])
                    ratio = frames / fps / duration if duration and duration > 0 else None
                    eligible = frames - 1 >= round(2 * fps)
                    usable = eligible and all(np.isfinite(values).all() for values in part_arrays(clip).values())
                    coverage.writerow([dataset, split, name, group, fps, frames, ratio, eligible, usable])
                    if not usable:
                        continue
                    for part, pose, velocity in signals(clip, fps, hand_mean):
                        speed = np.sqrt(np.mean(velocity ** 2, axis=1))
                        rms = np.sqrt(np.mean(speed ** 2))
                        # Isolated large impulses are a tracker-artifact proxy.
                        # Real abrupt motion may also trigger this diagnostic.
                        impulse = np.mean(speed[1:-1] > 6 * np.maximum(
                            .001, np.maximum(speed[:-2], speed[2:])))
                        for signal, x in (("pose", pose), ("velocity", velocity)):
                            freqs, power = spectrum(x, fps)
                            for cap in (8, 10):
                                summary = summarize_spectrum(freqs, power, cap)
                                if summary is None:
                                    continue
                                support = (freqs > 0) & (freqs <= cap)
                                density = power[support] / power[support].sum()
                                metrics.writerow({
                                    "dataset": dataset, "split": split, "id": name, "group": group,
                                    "part": part, "signal": signal, "cap": cap, **summary,
                                    "rms_vel": rms, "impulse_fraction": impulse,
                                    **{f"p{f:g}": p for f, p in zip(freqs[support], density)},
                                })
                    if split == "train" and example is None and 4 * fps < frames < 7 * fps and (
                            ratio is None or .9 <= ratio <= 1.1):
                        example = name
                        plot_example(dataset, name, clip, fps, hand_mean, args.out)


def plot_example(dataset, name, clip, fps, hand_mean, out):
    chosen = {"torso", "head", "arm_R", "wrist_R", "fingers_R", "jaw"}
    fig, axes = plt.subplots(len(chosen), 1, figsize=(9.2, 9), sharex=True)
    for ax, (part, _, velocity) in zip(axes, (s for s in signals(clip, fps, hand_mean) if s[0] in chosen)):
        freqs, times, coeff = stft(velocity, fs=fps, nperseg=round(fps),
                                   noverlap=round(.8 * fps), axis=0, boundary=None, padded=False)
        power = (np.abs(coeff) ** 2).mean(axis=1)
        power /= max(power.max(), 1e-12)
        mesh = ax.pcolormesh(times, freqs, 10 * np.log10(np.maximum(power, 1e-6)),
                             shading="auto", vmin=-37, vmax=0, cmap="viridis")
        ax.set(ylim=(0, 10), ylabel=f"{part}\nHz")
    axes[-1].set_xlabel("Time (s)")
    fig.subplots_adjust(left=.11, right=.87, hspace=.15, top=.92)
    fig.colorbar(mesh, cax=fig.add_axes([.9, .15, .018, .72]), label="dB relative to each panel peak")
    fig.suptitle(f"{dataset} | {name} | velocity STFT")
    fig.savefig(out / f"{dataset}_stft.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/processed/madis"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rig", type=Path, default=smplx_dir() / "smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0, help="Maximum clips per dataset/split (0 = all)")
    run(parser.parse_args())
