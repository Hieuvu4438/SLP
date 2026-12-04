"""Pool fold results while resampling repeated captions as clusters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.pilot_repeat_masked_signs import interval

ARMS = ("geometry_single", "geometry_repeat", "jepa_single", "jepa_repeat")
COMPARISONS = (("geometry_repeat", "geometry_single"), ("jepa_repeat", "jepa_single"),
               ("jepa_single", "geometry_single"), ("jepa_repeat", "geometry_repeat"))


def paired(scores, captions):
    summary = {f"{a}_minus_{b}": interval(scores[a] - scores[b], captions) for a, b in COMPARISONS}
    gr, gs, jr, js = (scores[k] for k in ("geometry_repeat", "geometry_single", "jepa_repeat", "jepa_single"))
    summary["target_by_repeat_interaction"] = interval((jr - js) - (gr - gs), captions)
    return summary


def group(archives, prefix, arms=ARMS):
    label = prefix + "caption"
    included = [x for x in archives if label in x]
    if not included:
        return {"queries": 0}
    names = np.concatenate([x[label] for x in included])
    scores = {k: np.concatenate([x[prefix + k] for x in included]) for k in arms}
    differences = paired(scores, names) if arms == ARMS else {
        f"{arms[1]}_minus_{arms[0]}": interval(scores[arms[1]] - scores[arms[0]], names)
    }
    return {"queries": len(names), "captions": len(set(names)),
            "arms": {k: interval(v, names) for k, v in scores.items()},
            "paired": differences}


def pool_variation(root):
    dirs = [root / f"variation{k}" for k in (0, 1)]
    folds = [json.loads((d / "summary.json").read_text()) for d in dirs]
    with np.load(dirs[0] / "scores_by_query.npz") as left, np.load(dirs[1] / "scores_by_query.npz") as right:
        archives = (left, right)
        names = np.concatenate([x["caption"] for x in archives])
        variation = {}
        for label, record in folds[0]["variation"].items():
            scores = {k: np.concatenate([x[f"variation_{label}_{k}"] for x in archives])
                      for k in record["arms"]}
            variation[label] = {
                "arms": {k: interval(v, names) for k, v in scores.items()},
                "paired_against_learned": {k: interval(scores["learned"] - v, names) for k, v in scores.items()
                                           if k != "learned"},
                "rescaled_minus_permuted": interval(scores["rescaled_learned"] - scores["rescaled_permuted"], names),
            }
        lexical = {}
        scopes = sorted({scope for fold in folds for scope in fold["lexical"]})
        for scope in scopes:
            features = next(fold["lexical"][scope] for fold in folds if scope in fold["lexical"])
            prefix = f"lexical_{scope}_"
            included = [x for x in archives if prefix + "caption" in x]
            captions = np.concatenate([x[prefix + "caption"] for x in included])
            scores = {k: np.concatenate([x[prefix + k] for x in included]) for k in features}
            lexical[scope] = {
                "queries": len(captions), "captions": len(set(captions)),
                "representations": {k: interval(v, captions) for k, v in scores.items()},
                "paired_win_rates_jepa_minus_physical": {
                    suffix: interval(scores[f"jepa_{suffix}"][:, 0] - scores[f"physical_{suffix}"][:, 0], captions)
                    for suffix in ("full", "rank64")
                },
            }
    return {"variation": variation, "lexical": lexical, "folds": folds}


def pool_contrast(root):
    dirs = [root / f"contrast{k}" for k in (0, 1)]
    folds = [json.loads((d / "summary.json").read_text()) for d in dirs]
    arms = ("finger_control", "finger_contrast")
    scopes = ("one_neighbor", "one_neighbor_finger", "exact", "exact_finger")
    with np.load(dirs[0] / "scores_by_query.npz") as left, np.load(dirs[1] / "scores_by_query.npz") as right:
        archives = (left, right)
        pooled = {scope: group(archives, scope + "_", arms) for scope in scopes}
        pooled["joint"] = group(archives, "", arms)
    return {"metrics": folds[0]["metrics"], "contrast_metrics": folds[0]["contrast_metrics"],
            "groups": pooled, "folds": folds}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variation-output", type=Path)
    p.add_argument("--contrast-output", type=Path)
    args = p.parse_args()
    dirs = [args.root / f"fold{k}" for k in (0, 1)]
    folds = [json.loads((d / "summary.json").read_text()) for d in dirs]
    if folds[0]["metrics"] != folds[1]["metrics"] or folds[0]["updates"] != folds[1]["updates"]:
        raise ValueError("Fold metrics and update budgets must match")
    with np.load(dirs[0] / "scores_by_query.npz") as left, np.load(dirs[1] / "scores_by_query.npz") as right:
        archives = (left, right)
        groups = {s: group(archives, k) for s, k in (
            ("joint", ""), ("one_neighbor", "one_neighbor_"), ("exact", "exact_"),
        )}
        gains = {k: np.concatenate([x[k][:, 0] - x[k][:, -1] for x in archives]) for k in ARMS}
        groups["joint"]["sample_energy_minus_point_mass"] = {
            k: interval(v, np.concatenate([x["caption"] for x in archives])) for k, v in gains.items()
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "metrics": folds[0]["metrics"], "contrast_metrics": folds[0]["contrast_metrics"],
        "groups": groups, "folds": folds,
    }, indent=2) + "\n")
    if args.variation_output:
        args.variation_output.parent.mkdir(parents=True, exist_ok=True)
        args.variation_output.write_text(json.dumps(pool_variation(args.root), indent=2) + "\n")
    if args.contrast_output:
        args.contrast_output.parent.mkdir(parents=True, exist_ok=True)
        args.contrast_output.write_text(json.dumps(pool_contrast(args.root), indent=2) + "\n")


if __name__ == "__main__":
    main()
