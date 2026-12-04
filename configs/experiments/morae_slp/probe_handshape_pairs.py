"""Measure conditional handshape specificity when arm similarity is matched."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from configs.experiments.morae_slp.probe_shared_clock import (
    PARTS,
    fit_clock,
    interval,
    make_pairs,
    read_poses,
    sample,
    sentence_key,
    signer,
)
from slp.data.sign_smplx import load_sign_smplx_split

ARMS, FINGERS = PARTS["arms"], PARTS["fingers"]


def pair_errors(reference, donor):
    warp = fit_clock(reference[:, ARMS], donor[:, ARMS])
    result = sample(donor, warp)
    mse = np.square(reference - result)
    return mse[:, ARMS].mean(), mse[:, FINGERS].mean()


def run(cfg):
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    pairs = make_pairs(train, val)
    poses = read_poses(val, set(range(len(val.inputs))))
    glosses = [row["gloss"].split() for row in val.inputs]
    words = list(map(set, glosses))
    buckets = defaultdict(list)
    for i, row in enumerate(val.inputs):
        buckets[signer(row), len(glosses[i])].append(i)
    tiers = (1.20, 1.50, 2.00)
    matched = {tier: defaultdict(list) for tier in tiers}
    close_gloss = {tier: defaultdict(list) for tier in tiers}
    eligible_with_overlap = 0
    for i, j in pairs:
        key_i = sentence_key(val.inputs[i])
        reference, _ = poses[i]
        positive, length = poses[j]
        p_arm, p_hand = pair_errors(reference, positive)
        candidates = []
        for k in buckets[signer(val.inputs[j]), len(glosses[j])]:
            if sentence_key(val.inputs[k])[0] == key_i[0] or glosses[k] == glosses[i]:
                continue
            nshared = len(words[i] & words[k])
            if nshared == 0:
                continue
            negative, n = poses[k]
            if not 0.8 <= n / length <= 1.2:
                continue
            n_arm, n_hand = pair_errors(reference, negative)
            gap = abs(np.log((p_arm + 1e-8) / (n_arm + 1e-8)))
            edit = sum(a != b for a, b in zip(glosses[i], glosses[k], strict=True))
            metrics = [float(p_arm < n_arm), float(p_hand < n_hand),
                       np.log((n_hand + 1e-8) / (p_hand + 1e-8)),
                       np.log((n_arm + 1e-8) / (p_arm + 1e-8))]
            candidates.append((gap, edit, k, metrics))
        eligible_with_overlap += bool(candidates)
        for tier in tiers:
            accepted = [c for c in candidates if c[0] <= np.log(tier)]
            if accepted:
                matched[tier][key_i].append(min(accepted)[-1])
            one_edit = [c for c in accepted if c[1] == 1]
            if one_edit:
                close_gloss[tier][key_i].append(min(one_edit)[-1])

    def record(group):
        if not group:
            return {"sentences": 0, "directed_pairs": 0, "estimate": None}
        out = np.stack([np.mean(rows, axis=0) for rows in group.values()])
        draws = np.random.default_rng(382).integers(len(out), size=(5000, len(out)))
        return {"sentences": len(out), "directed_pairs": sum(len(v) for v in group.values()),
                "estimate": interval(out, draws)}

    return {
        "split": "val",
        "eligible_directed_pairs": len(pairs),
        "with_same_signer_gloss_count_duration_and_at_least_one_shared_gloss": eligible_with_overlap,
        "channels": ["arm_pair_accuracy", "finger_pair_accuracy", "finger_log_mse_ratio",
                     "arm_log_mse_ratio"],
        "matched": {str(tier): record(rows) for tier, rows in matched.items()},
        "one_gloss_substitution": {str(tier): record(rows) for tier, rows in close_gloss.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    result = run(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
