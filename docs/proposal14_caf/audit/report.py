"""Aggregate probes from split-local scratch files, with paired text-cluster intervals."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gallery import CASES
from probes import split
from slp.evaluation.metrics import cluster_bootstrap_ci


def confusion(gt, pred):
    return [int(gt.sum()), int(pred.sum()), int((gt & pred).sum())]


def report(folder, corpus):
    sp = split(corpus)
    data = pd.concat([pd.read_csv(folder / f"{corpus}{suffix}.csv") for suffix in ("", "_s2")])
    data["ratio"] = data.P / data["T"]
    groups = {k: v.set_index("idx").sort_index() for k, v in data.groupby("mode")}
    a = groups["free"]
    assert len(a) == len(sp.inputs)
    for suffix in ("interaction", "high"):
        a = a.join(
            pd.read_csv(folder / f"{corpus}_{suffix}.csv").set_index("idx"), validate="one_to_one"
        )
    assert np.allclose(a.tip_world, a.raw, equal_nan=True)
    print(
        "\n",
        corpus,
        len(a),
        "duration sum ratio",
        a.P.sum() / a["T"].sum(),
        "mae",
        (a.P - a["T"]).abs().mean(),
        "under80 over120",
        (a.ratio < 0.8).sum(),
        (a.ratio > 1.2).sum(),
        "P10/50/90",
        a.ratio.quantile([0.1, 0.5, 0.9]).values,
    )
    print("means", a.replace(np.inf, np.nan).mean(numeric_only=True).round(4).to_dict())
    print(
        "medians",
        a[
            [
                "amp",
                "L_amp",
                "R_amp",
                "speed",
                "so3",
                "shape_amp",
                "face_amp",
                "wrist",
                "tip",
                "near_g",
                "near_p",
            ]
        ]
        .median()
        .round(3)
        .to_dict(),
    )
    print("both / hits / timed", a.both.sum(), a.hits.sum(), a.timed.sum())
    for hand in ("L", "R"):
        low = a[a[hand + "_low"] >= 3]
        print(
            hand,
            "lift",
            len(low),
            low[hand + "_lift"].mean(),
            "amp < .7",
            (a[hand + "_amp"] < 0.7).sum(),
        )
    same = a[a.ratio.between(0.95, 1.05)]
    print("matched duration near", len(same), confusion(same.near_g < 15, same.near_p < 15))
    print(
        "duration limits", (a.P == 40).sum(), (a.P == 400).sum(), "max shape amp", a.shape_amp.max()
    )
    print("fingertips near but wrists far", ((a.ptip < 4) & (a.near_p >= 15)).sum())
    for threshold in (10, 15, 20, 25):
        print("near", threshold, confusion(a.near_g < threshold, a.near_p < threshold))
    print(
        "high wrist",
        confusion(a.high_g < 15, a.high_p < 15),
        "eligible GT",
        np.isfinite(a.high_g).sum(),
    )
    for x, y, t in (("gtip", "ptip", 4), ("gnose", "pnose", 10), ("finger_g", "finger_p", 4)):
        eligible = a[np.isfinite(a[x])]
        print(x, len(eligible), confusion(eligible[x] < t, eligible[y] < t))
    print(
        "conditioned on near vs far",
        a.groupby(a.near_g < 15)[
            ["near_p", "near_g", "wrist", "rel", "so3", "tip", "hand", "ratio"]
        ]
        .mean()
        .round(3),
    )
    print("gallery")
    print(
        a.loc[
            CASES[corpus],
            [
                "T",
                "P",
                "wrist",
                "tip",
                "so3",
                "near_g",
                "near_p",
                "R_amp",
                "zero",
                "high_g",
                "high_p",
            ],
        ]
        .round(2)
        .to_string()
    )
    sub = groups["matched"]
    groups["subset"] = groups["free"].loc[sub.index]
    assert np.array_equal(groups["subset"].P, groups["swap"].P)
    print("n diff batch T", (sub.P != groups["subset"].P).sum())
    print(
        "n swapped same text",
        sum(
            sp.inputs[i]["text"] == sp.inputs[j]["text"]
            for i, j in zip(sub.index, np.roll(sub.index, -1))
        ),
    )
    for key, x in groups.items():
        print(
            key,
            *(
                round(x[col].mean(), 4)
                for col in "P body hand body_step hand_step wrist so3 tip rel amp shape_amp".split()
            ),
            confusion(x.near_g < 15, x.near_p < 15),
        )
    for k in ("swap", "oracle", "s2", "shrink", "cut", "fast"):
        control = groups["subset"] if k == "swap" else sub
        for col in ("body", "hand", "hand_step", "wrist", "tip", "so3", "rel", "amp"):
            diff = (groups[k][col] - control[col]).dropna()
            ci = cluster_bootstrap_ci(
                diff, [sp.inputs[i]["text"] for i in diff.index], n_boot=10000
            )
            print(k, col, len(diff), *(round(x, 4) for x in ci[:3]))


if __name__ == "__main__":
    for c in CASES:
        report(Path(sys.argv[1]), c)
