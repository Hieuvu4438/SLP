"""Test whether a V3 hand correction from one valid rendition transfers to another."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.probe_shared_clock import interval, sentence_key, signer
from configs.experiments.morae_slp.probe_v3_latent_headroom import HAND, target_poses
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats


def joint_error(pose: np.ndarray, reference: np.ndarray) -> np.ndarray:
    delta = ((pose - reference) ** 2).reshape(len(pose), -1, 3)
    return delta.mean(axis=-1)


def bounded(edit: np.ndarray, radius: float) -> np.ndarray:
    return edit * min(1., radius / max(float(np.sqrt(np.mean(edit ** 2))), 1e-8))


def top_fraction(values: np.ndarray) -> np.ndarray:
    keep = np.zeros(values.shape, dtype=bool)
    count = max(1, values.size // 4)
    keep.ravel()[np.argsort(values, axis=None, kind="stable")[-count:]] = True
    return keep


def matched_step(source: np.ndarray, step: np.ndarray) -> np.ndarray:
    agreed = np.sqrt(np.mean(source ** 2))
    size = max(float(np.sqrt(np.mean(step ** 2))), 1e-8)
    return step * (agreed / size)


def example(original, first, second, rng):
    original, first, second = [x[:, HAND] for x in (original, first, second)]
    update = bounded(.4 * (first - original), .30)
    loss_a, loss_b = [joint_error(original, x) for x in (first, second)]
    gain_a = loss_a - joint_error(original + update, first)
    gain_b = loss_b - joint_error(original + update, second)
    da, db = [(x - original).reshape(len(original), -1, 3) for x in (first, second)]
    edge = da - db
    alpha = np.clip(-(db * edge).sum(-1) / np.maximum((edge**2).sum(-1), 1e-12), 0, 1)
    average = (da + db).reshape(original.shape) * .5
    common = (db + edge * alpha[..., None]).reshape(original.shape)
    minimum = []
    for edit in (average, common):
        test = original + matched_step(update, edit)
        minimum.append(np.minimum(loss_a - joint_error(test, first),
                                  loss_b - joint_error(test, second)))
    disagreement = ((first - second) ** 2).reshape(len(first), -1, 3)
    mean_by_part = []
    for part in (slice(None), slice(0, 2), slice(2, None)):
        av, bv = gain_a[:, part], gain_b[:, part]
        biggest = top_fraction(av)
        after = top_fraction(np.abs(update.reshape(len(update), -1, 3)[:, part]).mean(-1))
        random = top_fraction(rng.random(av.shape))
        mean_by_part.append([
            av.mean(), bv.mean(), (bv > 0).mean(),
            bv[biggest].mean(), bv[after].mean(), bv[random].mean(),
            np.sqrt(disagreement[:, part].mean()),
            minimum[0][:, part].mean(), minimum[1][:, part].mean(),
            (minimum[0][:, part] < 0).mean(), (minimum[1][:, part] < 0).mean(),
        ])
    return np.array(mean_by_part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_yaml(args.run / "config.yaml")
    train, val = (load_sign_smplx_split(cfg, s) for s in ("train", "val"))
    training = {sentence_key(row) for row in train.inputs}
    groups = defaultdict(list)
    for i, row in enumerate(val.inputs):
        key = sentence_key(row)
        if key not in training:
            groups[key].append(i)
    rng = np.random.default_rng(173)
    measure = []
    ids = []
    mean, std = soke_stats()
    with np.load(args.predictions, allow_pickle=False) as archive:
        if set(archive.files) != {row["name"] for row in val.inputs}:
            raise ValueError("The V3 archive must match the full official validation split")
        for group in groups.values():
            instances = []
            for i, j in combinations(group, 2):
                r, s = val.inputs[i], val.inputs[j]
                if signer(r) == signer(s):
                    continue
                for index in (i, j):
                    pv = archive[val.inputs[index]["name"]]
                    first, second = target_poses([pv, pv], [val.targets[i], val.targets[j]],
                                                  mean, std)
                    instances.extend((example(pv, first, second, rng), example(pv, second,
                                                                                  first, rng)))
                ids.append((r["name"], s["name"]))
            if instances:
                measure.append(np.mean(instances, axis=0))
    values = np.stack(measure)
    draw = rng.integers(len(values), size=(5000, len(values)))
    result = {
        "split": "val", "recorded_pairs": ids, "sentences": len(values),
        "columns": ["gain_a", "gain_b", "positive_b", "gain_b_gain_a_top_quarter",
                    "gain_b_edit_size_top_quarter", "gain_b_random_quarter",
                    "target_disagreement_rms", "mean_worst_of_two_gain", "common_worst_of_two_gain",
                    "mean_fraction_harmed", "common_fraction_harmed"],
        "measures": {label: interval(values[:, i], draw)
                     for i, label in enumerate(("all_hands", "wrist", "fingers"))},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for part, stats in result["measures"].items():
        print(part, stats["mean"], flush=True)


if __name__ == "__main__":
    main()
