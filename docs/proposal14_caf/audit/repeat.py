"""Exact text repeats in CSL val, each pair of different recordings counted once."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from probes import split
from slp.evaluation.metrics import cluster_bootstrap_ci


def run(folder):
    df = pd.read_csv(folder / "csl.csv").query("mode=='free'").set_index("idx")
    sp = split("csl")
    df["text"] = [x["text"] for x in sp.inputs]
    pairs = [(i, j) for _, g in df.groupby("text") for i, j in combinations(g.index, 2)]
    i, j = np.array(pairs).T
    x, y = df.loc[i], df.loc[j]
    print("pairs, groups", len(i), x.text.nunique())
    for col in ("T", "P", "near_g", "near_p", "R_up_g", "R_up_p"):
        gap = abs(x[col].values - y[col].values)
        print(col, "mean gap", gap.mean(), "median gap", np.median(gap))
    for key in ("near_g", "near_p"):
        print(key, pd.crosstab(x[key].to_numpy() < 15, y[key].to_numpy() < 15))
    print(
        "gap delta",
        cluster_bootstrap_ci(
            abs(x.near_p.values - y.near_p.values) - abs(x.near_g.values - y.near_g.values),
            x.text,
            n_boot=10000,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
