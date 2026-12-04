"""Score common hand corrections against two independently signed references."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.probe_shared_clock import interval, sentence_key, signer
from configs.experiments.morae_slp.probe_v3_latent_headroom import HAND, target_poses
from configs.experiments.morae_slp.probe_v3_reference_agreement import joint_error
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variants", type=Path, nargs="+", required=True)
    parser.add_argument("--match-repair-rms", type=Path,
                        help="Shrink edits to the same per-clip RMS as this output archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.run / "config.yaml")
    train, val = (load_sign_smplx_split(cfg, s) for s in ("train", "val"))
    fit = {sentence_key(row) for row in train.inputs}
    ids = {r["name"]: i for i, r in enumerate(val.inputs)}
    groups = defaultdict(list)
    for i, row in enumerate(val.inputs):
        key = sentence_key(row)
        if key not in fit:
            groups[key].append(i)
    mean, std = soke_stats()
    all_rows = []
    with np.load(args.baseline, allow_pickle=False) as baseline:
        for name in baseline.files:
            index = ids[name]
            row = val.inputs[index]
            key = sentence_key(row)
            other = [j for j in groups.get(key, []) if signer(val.inputs[j]) != signer(row)]
            if not other:
                continue
            pose = baseline[name]
            j = min(other, key=lambda i: (abs(len(val.targets[i]) - len(pose)), i))
            r1, r2 = target_poses([pose, pose], [val.targets[index], val.targets[j]], mean, std)
            truths = [r1[:, HAND], r2[:, HAND]]
            all_rows.append((key, name, val.inputs[j]["name"], pose, truths))
    if not all_rows:
        raise ValueError("No independent rendition on the validation cohort")
    result = {"split": "val", "clips": len(all_rows), "columns": [
        "primary_mse_reduction", "alternate_mse_reduction", "worst_case_local_mse_reduction",
        "both_improved_fraction", "update_rms",
    ], "pairs": [[row[1], row[2]] for row in all_rows], "arms": {}}
    cap = {}
    if args.match_repair_rms:
        with np.load(args.match_repair_rms, allow_pickle=False) as truth:
            for _, name, _, base, _ in all_rows:
                ref = truth[name][:, HAND]
                cap[name] = np.sqrt(np.mean((ref - base[:, HAND])**2))
    rng = np.random.default_rng(221)
    blocks = {}
    for path in args.variants:
        values = defaultdict(list)
        with np.load(path, allow_pickle=False) as arm:
            for key, name, _, base, refs in all_rows:
                pred = arm[name]
                if len(pred) != len(base):
                    raise ValueError("Predictions have different duration on a shared clip")
                p, q = pred[:, HAND], base[:, HAND]
                if cap:
                    residual = p - q
                    size = np.sqrt(np.mean(residual**2))
                    p = q + residual * min(1., cap[name] / max(size, 1e-8))
                a, b = [joint_error(q, ref) - joint_error(p, ref) for ref in refs]
                worst = np.minimum(a, b)
                values[key].append([a.mean(), b.mean(), worst.mean(), (worst > 0).mean(),
                                    np.sqrt(np.mean((p - q)**2))])
        tag = path.parent.name
        blocks[tag] = np.stack([np.mean(v, axis=0) for v in values.values()])
        if len(blocks) == 1:
            result["sentences"] = len(blocks[tag])
            draws = rng.integers(result["sentences"], size=(5000, result["sentences"]))
        result["arms"][tag] = interval(blocks[tag], draws)
        print(tag, result["arms"][tag]["mean"], flush=True)
    if "repeat_common" in blocks and "repeat_mean" in blocks:
        result["common_minus_mean"] = interval(blocks["repeat_common"] - blocks["repeat_mean"],
                                               draws)
    if "repeat_risk" in blocks and "repeat_mean" in blocks:
        result["risk_minus_mean"] = interval(blocks["repeat_risk"] - blocks["repeat_mean"],
                                             draws)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
