"""Evaluate the fixed uniform-clock atlas comparison on an official holdout.

The rule is frozen from the receiver pilot: one train-only hit per interior
predicted occurrence, no target signer, the uniform clock and gain .70.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.pilot_receiver_slot_flow import HINT, native_motion, pose_chart, score
from configs.experiments.morae_slp.pilot_receiver_trust import compute_hint
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, joint_data
from configs.experiments.morae_slp.prepare_receiver_oof import atlas, lookup, resample
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import hand_chart
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


@torch.inference_mode()
def render(coarse, words, donor, library, stats):
    dev = library.device
    blocks = []
    for p, w, i in zip(coarse.split(40), words.split(40), donor.split(40), strict=True):
        q = hand_chart(p.to(dev).float(), stats)
        delta, _ = compute_hint(q, w.to(dev), i.to(dev), library)
        blocks.append((HINT * delta).cpu().numpy())
    return np.concatenate(blocks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("phoenix", "csl"), required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--train-spans", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    fit = load_sign_smplx_split(cfg, "train")
    vocab = {k: i + 2 for i, k in enumerate(sorted({
        w for row in fit.inputs for w in row["gloss"].split()
    }))}
    fold = {r["name"]: int(i) for r, i in zip(fit.inputs, input_folds(fit.inputs), strict=True)}
    library = atlas(args, cfg, fold)
    split = load_sign_smplx_split(cfg, args.split)
    rows = split.inputs
    names = [r["name"] for r in rows]
    plans = dict(line.split(":", 1) for line in args.plans.read_text().splitlines())
    if set(plans) != set(names):
        raise ValueError("The published prediction manifest does not match this split")
    alias = {w.casefold(): w for w in vocab}
    words, chosen, coarse = [], [], []
    with np.load(args.baseline, allow_pickle=False) as f:
        keys = [k if k in f else k.replace("/", "__") for k in names]
        if set(keys) != set(f.files):
            raise ValueError("The V3 prediction archive does not cover exactly this split")
        base = [f[k] for k in keys]
        for row, native in zip(rows, base, strict=True):
            p = resample(native)
            guessed = [alias.get(w.casefold(), w) for w in plans[row["name"]].split()] or ["<unk>"]
            # No use of holdout pose, gloss, or signer while deciding how to render.
            donor = lookup(library, guessed, p, len(native),
                           {"text": row["text"], "name": row["name"]})
            words.append(torch.tensor([vocab.get(w, 1) for w in guessed]))
            chosen.append(torch.tensor(donor, dtype=torch.long))
            coarse.append(p)
    stats = tuple(torch.as_tensor(t, device=dev) for t in standard_pose())
    raw = torch.from_numpy(library[0]).half()
    atlas_q = torch.cat([pose_chart(q.to(dev), stats).half() for q in raw.split(512)])
    del library, raw
    x = torch.from_numpy(np.stack(coarse)).half()
    d = render(x, pad_sequence(words, batch_first=True),
               pad_sequence(chosen, batch_first=True), atlas_q, stats)
    transfer = native_motion(base, d, stats)
    # Ground-truth motion enters only here.
    refs = joint_data([split.targets[i] for i in range(len(rows))])
    growth = dynamics_of(refs)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"data": args.data, "clips": len(rows), "split": args.split, "base_nfe": 5,
               "strength": HINT, "transfer_nfe": 0, "clock": "uniform",
               "plans": str(args.plans), "baseline": str(args.baseline), "arms": {}}
    a = score(args, "base", rows, base, refs, growth, None, args.output, summary)
    score(args, "transfer", rows, transfer, refs, growth, a, args.output, summary)
    summary["columns"] = list(summary["arms"]["base"]["scores"])
    (args.output / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
