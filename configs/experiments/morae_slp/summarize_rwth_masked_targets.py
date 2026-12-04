"""Aggregate the two held-out Phoenix folds with clip-clustered intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def combine(folds, resolve, first=None):
    outputs = {}
    for fold in folds:
        for clip, v in resolve(fold).items():
            if clip in outputs:
                raise ValueError("Clip occurs in multiple held-out folds")
            x = np.asarray(v, dtype=float)
            outputs[clip] = x if first is None else x[:, first]
    return outputs


def bootstrap(by_clip, against=None):
    if against is not None and by_clip.keys() != against.keys():
        raise ValueError("Paired comparison requires identical clips")
    rows = [x if against is None else x - against[k] for k, x in by_clip.items()]
    totals = np.array([len(x) for x in rows])
    sums = np.stack([x.sum(0) for x in rows]).reshape(len(rows), -1)
    draws = np.random.default_rng(99).integers(len(rows), size=(6000, len(rows)))
    samples = sums[draws].sum(1) / totals[draws].sum(1)[:, None]
    return {"mean": (sums.sum(0) / totals.sum()).tolist(),
            "ci95": np.percentile(samples, [2.5, 97.5], axis=0).tolist()}


def metrics(folds, section, field):
    return {
        (arm, mode): combine(folds, lambda x: x["arms"][arm][mode]["by_clip"], field)
        for arm, values in folds[0]["arms"].items() for mode, out in values.items()
        if section in out
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()

    def read(stem):
        return [json.loads((args.directory / f"{stem}_{i}.json").read_text()) for i in (0, 1)]

    masked, plans = read("fold"), read("plan")
    prediction = metrics(masked, "metrics", None)
    planning = metrics(plans, "restricted_top1", 0)
    result = {
        "n_samples": sum(f["trials"] for f in masked),
        "n_clips": sum(f["dev_clips"] for f in masked),
        "chance": sum(f["trials"] * f["chance"] for f in masked) / sum(f["trials"] for f in masked),
        "masked_columns": ["full_top1", "hand_top1", "full_margin", "hand_mse",
                           "hand_motion_ratio"],
        "masked": {"/".join(k): bootstrap(v) for k, v in prediction.items()},
        "oracle": {arm: bootstrap(combine(masked, lambda f: f["oracle"][arm]["by_clip"]))
                   for arm in masked[0]["oracle"]},
        "planning_restricted": {"/".join(k): bootstrap(v) for k, v in planning.items()},
        "planning_full": {},
        "paired": {},
    }
    for arm, mode in planning:
        values = [f["arms"][arm][mode] for f in plans]
        n = sum(v["full_trials"] for v in values)
        result["planning_full"][f"{arm}/{mode}"] = {
            key: sum(v[key] * v["full_trials"] for v in values) / n
            for key in ("full_top1", "full_top5")
        } | {"n": n}
    for a, b in (("jepa/joint", "reconstruct/joint"), ("jepa/joint", "pca/joint"),
                 ("reconstruct/joint", "reconstruct/text_only"),
                 ("reconstruct/text_only", "reconstruct/neither")):
        result["paired"][f"{a} minus {b}"] = bootstrap(
            prediction[tuple(a.split("/"))], prediction[tuple(b.split("/"))]
        )
    a = planning["categorical", "text_only"]
    b = {k: x[:, 0] for k, x in prediction["reconstruct", "text_only"].items()}
    result["paired"]["categorical/text_only minus reconstruct/text_only, top1"] = bootstrap(a, b)
    result["paired"]["categorical/text_only minus categorical/joint, top1"] = bootstrap(
        a, planning["categorical", "joint"]
    )

    paths = [args.directory / f"flow_{i}.json" for i in (0, 1)]
    flows = read("flow") if all(path.exists() for path in paths) else []
    if flows and all("oracle_label" in f["arms"] for f in flows):
        flow_scores = {}
        for arm in flows[0]["arms"]:
            seeds = list(flows[0]["arms"][arm])
            by_seed = [combine(flows, lambda f: f["arms"][arm][s]["by_clip"]) for s in seeds]
            flow_scores[arm] = {k: np.mean([v[k] for v in by_seed], axis=0) for k in by_seed[0]}
        result["flow"] = {arm: bootstrap(x) for arm, x in flow_scores.items()}
        result["flow_paired_vs_direct"] = {
            arm: bootstrap(x, flow_scores["direct_flow"]) for arm, x in flow_scores.items()
            if arm != "direct_flow"
        }
        result["flow_paired_vs_null"] = {
            arm: bootstrap(flow_scores[arm], flow_scores["trained_plan_null"])
            for arm in ("text_posterior", "text_argmax", "permuted_posterior", "oracle_label")
        }
        result["flow_posterior_minus_permuted"] = bootstrap(
            flow_scores["text_posterior"], flow_scores["permuted_posterior"]
        )
    path = args.directory / "summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path, flush=True)


if __name__ == "__main__":
    main()
