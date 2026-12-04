"""Make compact tables and figures from the spectral and FK audit CSVs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectral_audit import CUTOFFS, DATASETS


def paired_ci(frame, left, right):
    diff = (frame[left] - frame[right]).dropna()
    grouped = diff.groupby(level="group")
    sums = grouped.sum().to_numpy()
    counts = grouped.count().to_numpy()
    rng = np.random.default_rng(527)
    sampled = rng.integers(len(sums), size=(1000, len(sums)))
    draws = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return len(diff), diff.mean(), *np.quantile(draws, [.025, .975])


def spectral_tables(spectra, clips, out):
    good = clips.duration_ratio.isna() | clips.duration_ratio.between(.9, 1.1)
    clips["duration_consistent"] = good
    clips["strict"] = good & clips.usable
    clips.groupby(["dataset", "split"]).agg(
        sampled=("id", "size"), usable=("usable", "sum"), strict=("strict", "sum"),
        fps_min=("fps", "min"), fps_max=("fps", "max"),
        median_duration_ratio=("duration_ratio", "median"),
    ).to_csv(out / "coverage.csv")
    clips[clips.dataset == "how2sign"].groupby(["split", "fps"]).agg(
        sampled=("id", "size"), strict=("strict", "sum"),
        median_duration_ratio=("duration_ratio", "median")
    ).to_csv(out / "how2sign_fps.csv")
    spectra = spectra.merge(clips[["dataset", "split", "id", "strict", "fps"]],
                            on=["dataset", "split", "id"], validate="many_to_one")
    rows = []
    median_columns = ["f50", "f90", *(f"gt{f}" for f in CUTOFFS), "rms_vel", "impulse_fraction"]
    cohorts = {
        "all": spectra,
        "strict": spectra[spectra.strict],
        "h2s_24": spectra[spectra.strict & (spectra.dataset == "how2sign") & (spectra.fps == 24)],
    }
    stats = []
    for cohort, frame in cohorts.items():
        grouped = frame.groupby(["dataset", "split", "cap", "signal", "part"])
        stats.append(grouped[median_columns].median().assign(n=grouped.size(), cohort=cohort))
        piv = frame.pivot(index=["dataset", "split", "cap", "signal", "group", "id"],
                          columns="part", values="gt3")
        for index, sub in piv.groupby(level=[0, 1, 2, 3]):
            for hand in ("L", "R"):
                for other in ("wrist", "arm", "torso"):
                    right = other if other == "torso" else f"{other}_{hand}"
                    left = f"fingers_{hand}"
                    rows.append((cohort, *index, left, right, *paired_ci(sub, left, right)))
    pd.concat(stats).to_csv(out / "band_summary.csv", float_format="%.6g")
    pd.DataFrame(rows, columns=["cohort", "dataset", "split", "cap", "signal",
                               "left", "right", "n", "mean_diff", "ci_low", "ci_high"]
                 ).to_csv(out / "paired_band_differences.csv", index=False, float_format="%.6g")
    plot_psd(cohorts["strict"], out)


def plot_psd(spectra, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey="row", layout="constrained")
    freq = np.arange(.5, 10.5, .5)
    fields = [f"p{f:g}" for f in freq]
    chosen = ("torso", "head", "arm_R", "wrist_R", "fingers_R", "jaw", "expression")
    for i, signal in enumerate(("pose", "velocity")):
        for ax, dataset in zip(axes[i], DATASETS):
            q = spectra[(spectra.signal == signal) & (spectra.dataset == dataset) &
                        (spectra.cap == 10) & (spectra.split == "train")]
            for part in chosen:
                p = q[q.part == part][fields].mean().to_numpy()
                ax.semilogy(freq, p, label=part)
            for cut in (2, 3, 5, 8):
                ax.axvline(cut, color="0.75", lw=.6, ls=":")
            ax.set(title=f"{dataset} · {signal}", ylim=(.00015, 1), xlim=(.5, 10))
    for ax in axes[-1]:
        ax.set_xlabel("Hz")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean normalized power per bin")
    axes[0, -1].legend(fontsize=8, ncol=2)
    fig.savefig(out / "part_psd.png", dpi=170)
    plt.close(fig)


def deletion_tables(deletion, out):
    fields = ["rot_deg", "wrist_cm", "tips_cm", "tips_p95_cm", "local_tips_cm", "local_tips_p95_cm"]
    groups = deletion.groupby(["dataset", "part", "cutoff"])
    summary = groups[fields].median().assign(n=groups.size())
    summary.to_csv(out / "deletion_summary.csv", float_format="%.6g")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True, layout="constrained")
    for dataset, ax in zip(DATASETS, axes):
        for group in ("arm_R", "wrist_R", "fingers_R", "manual_R"):
            block = summary.loc[dataset, group]
            ax.plot(block.index, block["tips_p95_cm"], marker="o", label=group)
        ax.set(title=dataset, xlabel="Low-pass cutoff (Hz)", xticks=CUTOFFS)
    axes[0].set_ylabel("Fingertip displacement (cm)\nmedian of per-clip p95")
    axes[-1].legend(fontsize=8)
    fig.savefig(out / "band_deletion.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spectrum", type=Path, required=True)
    p.add_argument("--deletion", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spectral_tables(pd.read_csv(args.spectrum / "spectra.csv"),
                    pd.read_csv(args.spectrum / "clips.csv"), args.out)
    deletion_tables(pd.read_csv(args.deletion), args.out)
