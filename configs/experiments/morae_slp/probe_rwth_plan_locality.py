"""Intervene on one known plan occurrence while holding caption, frames and Gaussian fixed."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.fit_rwth_timeline import rasterize
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import FrameHints, generate
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_lexical_alignment import VIEW, LocalGloss
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, sample
from methods.morae_slp.gloss import GlossVocab


def alternatives(train):
    context = defaultdict(Counter)
    for row in train:
        for left, center, right in zip(row, row[1:], row[2:], strict=False):
            if min(left, center, right) > 1:
                context[left, right][center] += 1
    return context


def trials(data, inventory):
    rows, selected = [], []
    for i, (sequence, durations) in enumerate(zip(data["sequence"], data["duration"], strict=True)):
        if not durations.isfinite().all() or len(sequence) < 3:
            continue
        seq = sequence.tolist()
        segments = rasterize(range(len(seq)), durations)
        options = []
        for j in range(1, len(seq) - 1):
            a, old, b = seq[j - 1:j + 2]
            if min(a, old, b) <= 1:
                continue
            pool = inventory.get((a, b), {})
            swaps = [(n, word) for word, n in pool.items() if n >= 5 and word not in seq]
            width = int((segments == j).sum())
            if not swaps or not 3 <= width <= FRAMES // 4:
                continue
            distant = (segments < j - 1) | (segments > j + 1)
            # A shifted edit of equal width must fit entirely beyond the neighboring signs.
            remote = [k for k in range(FRAMES - width + 1) if distant[k:k + width].all()]
            if not remote:
                continue
            n, new = max(swaps)
            options.append((n, j, old, new, remote, width, distant))
        if options:
            _, j, original, new, remote, width, distant = max(options, key=lambda v: v[:2])
            hit = segments == j
            shift = min(remote, key=lambda v: abs(v - np.flatnonzero(hit)[0]))
            shifted = (np.arange(FRAMES) >= shift) & (np.arange(FRAMES) < shift + width)
            # Keep evaluation outside both possible edit regions.
            outside = distant & ~shifted
            if not outside.any():
                continue
            rows.append({"clip": data["rows"][i]["name"], "slot": j, "from": original,
                         "to": new, "region": hit, "shifted": shifted, "outside": outside})
            selected.append(i)
    return selected, rows


@torch.no_grad()
def read_logits(poses, net, view):
    features = torch.stack([
        torch.from_numpy(sample(v, np.linspace(0, len(v) - 1, FRAMES)).astype(np.float32))
        for v in poses
    ]).to(next(net.parameters()).device)
    return torch.cat([net(q) for q in features[:, :, view].split(48)]).cpu().numpy()


def read_scores(rows, generated, readers, local_vocab, full_vocab):
    anchor, edited, shifted = generated
    totals = []
    for i, (y, a, b) in enumerate(zip(anchor, edited, shifted, strict=True)):
        r = rows[i]
        roi, far = r["region"], r["outside"]
        roi = roi[np.minimum(((np.arange(len(y)) + .5) * FRAMES / len(y)).astype(int), FRAMES - 1)]
        far = far[np.minimum(((np.arange(len(y)) + .5) * FRAMES / len(y)).astype(int), FRAMES - 1)]
        delta0 = np.square(a[:, 24:120] - y[:, 24:120]).mean(1)
        delta1 = np.square(b[:, 24:120] - y[:, 24:120]).mean(1)
        totals.append([float(delta0[roi].mean()), float(delta0[far].mean()),
                       float(delta1[roi].mean()), float(delta1[far].mean())])
    lexical = []
    for _, net, view in readers:
        base, edit, moved = [read_logits(p, net, view) for p in generated]
        scores = []
        for i, r in enumerate(rows):
            a = full_vocab.index[local_vocab[r["from"]]]
            b = full_vocab.index[local_vocab[r["to"]]]
            gap = base[i, :, b] - base[i, :, a]
            change = edit[i, :, b] - edit[i, :, a] - gap
            control = moved[i, :, b] - moved[i, :, a] - gap
            scores.append([(change[r["region"]]).mean(), (control[r["region"]]).mean(),
                           (change[r["region"]] - control[r["region"]]).mean()])
        lexical.append(np.asarray(scores))
    return np.column_stack((totals, *lexical))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--readers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--parts", nargs="+", choices=tuple(VIEW), default=["full"])
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _, model = load_v3(args.v3, args.output.parent)
    train, val = [torch.load(args.cache / f"{k}.pt", weights_only=True, map_location="cpu")
                  for k in ("train", "val")]
    selected, rows = trials(val, alternatives([z.tolist() for z in train["sequence"]]))
    if not rows:
        raise ValueError("No validated one-occurrence interventions")
    print("eligible clips", len(rows), flush=True)
    data = {"rows": [val["rows"][i] for i in selected]}
    for k in ("text", "valid", "length"):
        data[k] = val[k][selected].to(model.device)
    paths = val["dense"][selected].to(model.device)
    choices = [paths, paths.clone(), paths.clone()]
    for i, r in enumerate(rows):
        choices[1][i, r["region"]] = r["to"]
        choices[2][i, r["shifted"]] = r["to"]
    hints = FrameHints(len(val["vocab"]), model.gen.dit.inp.out_features).to(model.device).eval()
    weights = torch.load(args.weights, weights_only=True, map_location=model.device)
    model.gen.dit.load_state_dict(weights["dit"])
    hints.load_state_dict(weights["hints"])
    vocab = GlossVocab.from_items(train["rows"])
    readers = []
    for part in args.parts:
        view = VIEW[part]
        for f in (0, 1):
            net = LocalGloss(len(np.arange(133)[view]), len(vocab)).to(model.device).eval()
            state = torch.load(args.readers / f"{part}_fold{f}.pt", map_location=model.device,
                               weights_only=True)
            net.load_state_dict(state)
            readers.append((f"{part}_{f}", net, view))
    effects = []
    for seed in args.seeds:
        model.ctx.seed = seed
        generated = [generate(model, data, hints, p, 5, 24, 1.) for p in choices]
        effects.append(read_scores(rows, generated, readers, val["vocab"], vocab))
    scores = np.mean(effects, axis=0)
    draw = np.random.default_rng(1709).integers(len(scores), size=(6000, len(scores)))
    result = {"split": "val", "n": len(scores), "nfe": 5, "oracle_plan": True,
              "seeds": args.seeds, "mean_by_seed": np.stack(effects).mean(1).tolist(),
              "columns": ["true_edit_roi_mse", "true_edit_outside_mse", "shifted_edit_roi_mse",
                          "shifted_edit_outside_mse"] + [
                              f"ctc_{name}_{k}" for name, _, _ in readers
                              for k in ("margin_gain", "shifted_gain", "paired_delta")],
              "mean": scores.mean(0).tolist(),
              "ci95": np.percentile(scores[draw].mean(1), (2.5, 97.5), axis=0).tolist(),
              "clips": [r["clip"] for r in rows],
              "per_clip": scores.tolist()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in ("clips", "per_clip")}, flush=True)


if __name__ == "__main__":
    main()
