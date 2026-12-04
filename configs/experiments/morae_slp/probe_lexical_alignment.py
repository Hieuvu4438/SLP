"""Cross-fit a pose-only CTC probe and test local evidence for real lexical substitutions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.pilot_retimed_flow import prepared_poses
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, interval
from configs.experiments.morae_slp.probe_v3_caption_time import lexical_pairs
from methods.morae_slp.gloss import GlossVocab, ctc, greedy, word_error_rate
from methods.morae_slp.gloss_posterior import occurrence_posteriors
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split

BODY = [*range(30), *range(120, 133)]
VIEW = {"full": slice(None), "body": BODY, "fingers": slice(30, 120)}


class LocalGloss(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.emb = nn.Conv1d(n_in, 192, 1)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(192, 192, 5, dilation=d, padding=2 * d),
                          nn.GELU(), nn.Conv1d(192, 192, 1), nn.Dropout(.10))
            for d in (1, 2, 4)
        )
        self.end = nn.Conv1d(192, n_out, 1)

    def forward(self, x):
        h = self.emb(x.transpose(1, 2))
        for block in self.layers:
            h = h + block(h)
        return self.end(h).transpose(1, 2).float().log_softmax(-1)


def fit_motion(poses, seqs, ids, updates, dim, labels, seed):
    device = poses.device
    torch.manual_seed(seed)
    net = LocalGloss(dim, labels).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=8e-4)
    rng = np.random.default_rng(seed)
    lens = torch.full((48,), FRAMES, dtype=torch.long, device=device)
    for step in range(updates):
        chosen = rng.choice(ids, size=len(lens), replace=False)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            lp = net(poses[chosen])
            loss = ctc(lp, lens, [seqs[k] for k in chosen])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.)
        opt.step()
        if (step + 1) % 500 == 0 or step + 1 == updates:
            print(seed, step + 1, float(loss.detach().cpu()), flush=True)
    return net.eval()


def token_support(lp, a, b, j):
    za, ta = occurrence_posteriors(lp, a)
    zb, tb = occurrence_posteriors(lp, b)
    weights = ta[:, j] + tb[:, j]
    weights /= max(weights.sum(), 1e-9)
    delta = lp[:, a[j]] - lp[:, b[j]]
    equal = np.zeros(len(lp))
    low, high = j * len(lp) // len(a), (j + 1) * len(lp) // len(a)
    equal[low:high] = 1 / (high - low)
    # Compare a contiguous span of equal duration at a shifted location.
    shifted = np.roll(weights, max(len(lp) // 3, 1))
    entropy = -float(np.sum(weights * np.log(weights.clip(1e-12))))
    return np.array([za - zb, weights @ delta, equal @ delta,
                     shifted @ delta, delta.mean(), np.exp(entropy)]), weights


@torch.no_grad()
def read_scores(net, fit, val, fold_ids, val_tokens, store_fit, device):
    store = {}
    for k, x in (("fit", fit), ("val", val)):
        ids = fold_ids if k == "fit" else np.arange(len(x))
        if k == "fit":
            ids = np.array([i for i in ids if i in store_fit])
        batch = {}
        hyps = []
        for start in range(0, len(ids), 64):
            chosen = ids[start:start + 64]
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                lp = net(x[chosen])
            if k == "val":
                hyps.extend(greedy(lp, torch.full((len(chosen),), FRAMES)))
            batch.update(zip(chosen.tolist(), lp.cpu().numpy(), strict=True))
        store[k] = batch
        if k == "val":
            store["wer"] = word_error_rate(hyps, [v.tolist() for v in val_tokens])
    return store


def summarize(values):
    if not values:
        return {"count": 0}
    v = np.asarray(values)
    rng = np.random.default_rng(284)
    draw = rng.integers(len(v), size=(5000, len(v)))
    return {"count": len(v), "metrics": interval(v, draw),
            "correct_fraction": (v[:, :5] > 0).mean(0).tolist()}


def evaluate_pairs(pairs, seqs, probabilities, seen):
    rows = []
    store = {}
    for i, j in pairs:
        a, b = seqs[i].tolist(), seqs[j].tolist()
        if 1 in a or 1 in b:
            continue
        swap = next(k for k, (s, t) in enumerate(zip(a, b, strict=True)) if s != t)
        if min(seen[i][a[swap]], seen[i][b[swap]], seen[j][a[swap]], seen[j][b[swap]]) < 3:
            continue
        left, left_weights = token_support(probabilities[i], a, b, swap)
        right, right_weights = token_support(probabilities[j], b, a, swap)
        rows.append((left + right) / 2)
        store[f"{i}|{j}"] = {"index": swap, "margins": [left.tolist(), right.tolist()],
                              "left_mass": left_weights.tolist(),
                              "right_mass": right_weights.tolist()}
    return summarize(rows), store


def cross_view(pairs, align, scores, seqs, seen):
    """Use one view for alignment and another for reading lexical evidence."""
    rows = []
    for i, j in pairs:
        a, b = seqs[i].tolist(), seqs[j].tolist()
        if 1 in a or 1 in b:
            continue
        k = next(k for k, (s, t) in enumerate(zip(a, b, strict=True)) if s != t)
        if min(seen[i][a[k]], seen[i][b[k]], seen[j][a[k]], seen[j][b[k]]) < 3:
            continue
        pair = []
        for clip, correct, swapped in ((i, a, b), (j, b, a)):
            _, weights = token_support(align[clip], correct, swapped, k)
            gap = scores[clip][:, correct[k]] - scores[clip][:, swapped[k]]
            width = len(weights)
            lo, hi = k * width // len(a), (k + 1) * width // len(a)
            shifted = np.roll(weights, width // 3)
            pair.append([weights @ gap, gap[lo:hi].mean(), shifted @ gap, gap.mean()])
        row = np.mean(pair, axis=0)
        rows.append(np.r_[row, row[0] - row[1:]])
    return summarize(rows)


def run_cross_view(a, b, seqs, vs, ps, pv, selected, fs, vocab, output, device):
    arms = {}
    for part in ("body", "fingers"):
        x, y = a[:, :, VIEW[part]], b[:, :, VIEW[part]]
        emissions, counts, validation = {}, {}, []
        for f in (0, 1):
            net = LocalGloss(x.shape[-1], len(vocab)).to(device).eval()
            state = torch.load(output / f"{part}_fold{f}.pt", map_location=device,
                               weights_only=True)
            net.load_state_dict(state)
            train_count = Counter(label for i in np.flatnonzero(fs != f)
                                  for label in seqs[i].tolist())
            scored = read_scores(net, x, y, np.flatnonzero(fs == f), vs, selected, device)
            emissions.update(scored["fit"])
            counts.update(dict.fromkeys(scored["fit"], train_count))
            validation.append((scored["val"], dict.fromkeys(scored["val"], train_count)))
        arms[part] = emissions, counts, validation
    stats = {}
    for aligner, reader in (("body", "fingers"), ("fingers", "body")):
        a_fit, _, a_val = arms[aligner]
        r_fit, r_count, r_val = arms[reader]
        stats[f"{aligner}_to_{reader}"] = {
            "train_oof": cross_view(ps, a_fit, r_fit, seqs, r_count),
            "val_by_fold": [
                cross_view(pv, va, vr, vs, counts)
                for (va, _), (vr, counts) in zip(a_val, r_val, strict=True)
            ],
        }
    return {"columns": ["aligned", "ordinal", "shifted", "clip", "aligned_minus_ordinal",
                        "aligned_minus_shifted", "aligned_minus_clip"], "arms": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("phoenix_smplx", "csl_smplx"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2500)
    parser.add_argument("--parts", nargs="+", choices=("full", "body", "fingers"),
                        default=["full", "body"])
    parser.add_argument("--cross-view", action="store_true",
                        help="Reuse saved body and finger folds for a cross-view audit")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(Path("configs/data") / f"{args.data}.yaml")
    train, val = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    a, b = (torch.as_tensor(prepared_poses(split)[0], device=device) for split in (train, val))
    vocab = GlossVocab.from_items(train.inputs)
    seqs, vs = ([vocab.encode(x.get("gloss")) for x in split.inputs] for split in (train, val))
    ps, _ = lexical_pairs(train.inputs)
    pv, _ = lexical_pairs(val.inputs)
    selected = {i for pair in ps for i in pair}
    fs = input_folds(train.inputs)
    if args.cross_view:
        audit = run_cross_view(a, b, seqs, vs, ps, pv, selected, fs, vocab, args.output, device)
        (args.output / "cross_view.json").write_text(json.dumps(audit, indent=2) + "\n")
        return
    result = {"data": args.data, "updates": args.updates,
              "fit_partition_sizes": np.bincount(fs).tolist(),
              "columns": ["ctc_sequence_log_ratio", "posterior_local_margin",
                          "equal_length_local_margin", "shifted_local_margin",
                          "whole_clip_margin", "effective_frames"],
              "train_pairs": len(ps), "val_pairs": len(pv), "arms": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        index = VIEW[part]
        train_poses, val_poses = a[:, :, index], b[:, :, index]
        emissions, counts, val_models, history = {}, {}, [], []
        for f in (0, 1):
            test_indices = np.flatnonzero(fs == f)
            fit_indices = np.flatnonzero(fs != f)
            train_count = Counter(label for i in fit_indices for label in seqs[i].tolist())
            net = fit_motion(train_poses, seqs, fit_indices, args.updates,
                             train_poses.shape[-1], len(vocab), 2401 + f)
            item = read_scores(net, train_poses, val_poses, test_indices, vs, selected, device)
            history.append(item["wer"])
            emissions.update(item["fit"])
            counts.update(dict.fromkeys(item["fit"], train_count))
            val_models.append((item["val"], train_count))
            torch.save(net.state_dict(), args.output / f"{part}_fold{f}.pt")
        fitted, fit_details = evaluate_pairs(ps, seqs, emissions, counts)
        evaluated = [
            evaluate_pairs(pv, vs, predictions, dict.fromkeys(predictions, counter))[0]
            for predictions, counter in val_models
        ]
        result["arms"][part] = {"train_oof": fitted, "val_folds": evaluated, "val_wer": history}
        with (args.output / f"{part}_train_masks.json").open("w") as handle:
            json.dump({"train_ids": [x["name"] for x in train.inputs], "pairs": fit_details}, handle)
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(part, json.dumps(result["arms"][part]), flush=True)


if __name__ == "__main__":
    main()
