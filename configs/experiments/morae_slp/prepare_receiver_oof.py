"""Join out-of-fold coarse poses, gloss timing, and train-only atlas exemplars."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.prepare_rwth_timeline import timing
from configs.experiments.morae_slp.probe_articulated_donors import GRID, collect, corpus_clips
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, sample
from configs.experiments.morae_slp.probe_wrist_hand_factorial import ALIGNMENT
from methods.morae_slp.retrieval import normalise
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, madis_crop

PHASE = (np.arange(FRAMES) + .5) / FRAMES
ATLAS_GRID = np.linspace(0., 1., GRID)


def construction(parser):
    parser.add_argument("--data", choices=("phoenix", "csl"), required=True)
    parser.add_argument("--train-oof", type=Path, required=True)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    parser.add_argument("--train-spans", type=Path)
    parser.add_argument("--dev-spans", type=Path)


def read_oof(file, official):
    names = [r["name"] for r in official]
    fold = input_folds(official)
    with np.load(file, allow_pickle=False) as data:
        if data["names"].tolist() != names or not np.array_equal(data["folds"], fold):
            raise ValueError("The OOF cache disagrees with the official train split or fold assignment")
        if data["alignment"].item() != "native" or int(data["nfe"]) != 3:
            raise ValueError("Expected native-grid three-step rollouts")
        if data["channels"].tolist() != list(range(133)):
            raise ValueError("The receiver and private hand targets require the full pose")
        x = data["poses"]
    if x.shape != (len(names), FRAMES, 133) or not np.isfinite(x).all():
        raise ValueError("Invalid OOF pose tensor")
    return x, {name: int(label) for name, label in zip(names, fold, strict=True)}


def atlas(args, cfg, fold):
    raw = collect(args, cfg)[0]
    data, candidates = [np.zeros((GRID, 133), dtype=np.float32)], defaultdict(list)
    names, signers, texts, context, lengths, folds = [""], [""], [""], [("", "")], [0], [-1]
    for word, occurrences in raw.items():
        for x in occurrences:
            candidates[word].append(len(data))
            data.append(x.motion)
            names.append(x.stem)
            signers.append(x.signer)
            texts.append(x.caption)
            context.append(x.neighbors)
            lengths.append(x.length)
            folds.append(fold[x.stem])
    return (np.stack(data), np.array(names), np.array(signers), np.array(texts), np.array(context),
            np.array(lengths), np.array(folds), {k: np.asarray(v) for k, v in candidates.items()})


def resample(source):
    return sample(source, np.linspace(0, len(source) - 1, FRAMES)).astype(np.float32)


def retime(x, reference, target):
    # w maps time on the generated grid to time on the real grid.
    a, b = (np.ascontiguousarray(q[:, ALIGNMENT], dtype=np.float64) for q in (x, reference))
    w = fit_clock(a, b)
    boundaries = np.interp(target * (FRAMES - 1), w, np.arange(FRAMES)) / (FRAMES - 1)
    return sample(reference, w).astype(np.float32), boundaries


def lookup(library, seq, x, duration, row, source_fold=None, signer=None):
    poses, names, signers, texts, context, lengths, folds, words = library
    answer = [0] * len(seq)
    for j in range(1, len(seq) - 1):
        word = seq[j]
        pool = words.get(word)
        if pool is None:
            continue
        okay = (names[pool] != row["name"]) & (texts[pool] != normalise(row["text"]))
        if source_fold is not None:
            okay &= (folds[pool] != source_fold) & (signers[pool] != signer)
        pool = pool[okay]
        if not len(pool):
            continue
        # Capped deterministic shortlist, using neither the target signer nor the target hands.
        pool = pool[np.linspace(0, len(pool) - 1, min(len(pool), 40), dtype=int)]
        width = max(duration / len(seq), 4.)
        near = (seq[j - 1], seq[j + 1])
        times = (j + ATLAS_GRID) / len(seq) * (FRAMES - 1)
        arm = sample(x[:, ALIGNMENT], times)
        shape = np.square(poses[pool, :, ALIGNMENT] - arm[None]).mean((1, 2))
        delta = abs(np.log(lengths[pool] / width))
        same = (context[pool] == near).sum(axis=1)
        answer[j] = int(pool[np.argmin(shape + .50 * delta - .20 * same)])
    return answer


def padded(rows, vocab):
    sequences = [torch.tensor([vocab.get(word, 1) for word in r["words"]]) for r in rows]
    return {
        "names": [r["name"] for r in rows],
        "words": pad_sequence(sequences, batch_first=True),
        "donors": pad_sequence([torch.tensor(r["donor"], dtype=torch.long) for r in rows],
                               batch_first=True),
    }


def cache_fit(args, cfg, library, x, fold, index, vocab):
    records, coarse, targets, bounds = [], [], [], []
    for row, signer, spans, frames, motion in corpus_clips(args, cfg, "train"):
        durations = timing(spans, frames)
        if durations is None:
            continue
        truth = madis_crop(motion)
        name = row["name"]
        q = x[index[name]]
        actual = np.r_[0., np.cumsum(durations)]
        y, new = retime(q, resample(truth), actual)
        words = [s[0] for s in spans]
        donor = lookup(library, words, q, len(truth), row, fold[name], signer)
        records.append({"name": name, "words": words, "donor": donor})
        coarse.append(q)
        targets.append(y)
        bounds.append(torch.from_numpy(new.astype(np.float32)))
    print("Supervised out-of-fold training clips", len(records), flush=True)
    out = padded(records, vocab)
    out["coarse"] = torch.from_numpy(np.stack(coarse)).half()
    out["target"] = torch.from_numpy(np.stack(targets)).half()
    out["bounds"] = pad_sequence(bounds, batch_first=True, padding_value=1.)
    return out


def cache_dev(args, cfg, library, vocab):
    dev = load_sign_smplx_split(cfg, "val")
    plans = dict(line.split(":", 1) for line in args.plans.read_text().splitlines())
    word_case = {k.casefold(): k for k in vocab}
    rows = [r for r in dev.inputs]
    labels = {}
    for row, _, spans, frames, _ in corpus_clips(args, cfg, "val"):
        duration = timing(spans, frames)
        if duration is not None:
            labels[row["name"]] = [s[0] for s in spans], np.r_[0., np.cumsum(duration)]
    out = {}
    for name, path in (("coarse", args.coarse), ("v3", args.v3)):
        predicted, known, motions, bounds, metadata = [], [], [], [], []
        with np.load(path, allow_pickle=False) as file:
            for i, row in enumerate(rows):
                key = row["name"]
                if key not in plans:
                    raise ValueError(f"Missing text prediction for {key}")
                p = file[key if key in file else key.replace("/", "__")]
                motion = resample(p)
                words = [word_case.get(k.casefold(), k) for k in plans[key].split()] or ["<unk>"]
                donor = lookup(library, words, motion, len(p), row)
                predicted.append({"name": key, "words": words, "donor": donor})
                motions.append(motion)
                if key in labels:
                    gs, b = labels[key]
                    paired = lookup(library, gs, motion, len(p), row)
                    known.append({"name": key, "words": gs, "donor": paired})
                    bounds.append(torch.tensor(b, dtype=torch.float32))
                    metadata.append(i)
        out[name] = {"predicted": padded(predicted, vocab), "known": padded(known, vocab),
                     "source": torch.from_numpy(np.stack(motions)).half(),
                     "known_ids": torch.tensor(metadata, dtype=torch.long),
                     "bounds": pad_sequence(bounds, batch_first=True, padding_value=1.)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    construction(p)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    official = load_sign_smplx_split(cfg, "train").inputs
    x, fold = read_oof(args.train_oof, official)
    library = atlas(args, cfg, fold)
    vocab = {k: i + 2 for i, k in enumerate(sorted({
        w for row in official for w in row["gloss"].split()
    }))}
    fit = cache_fit(args, cfg, library, x, fold, {r["name"]: i for i, r in enumerate(official)}, vocab)
    del x
    dev = cache_dev(args, cfg, library, vocab)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(fit, args.output / "fit.pt")
    torch.save(dev, args.output / "dev.pt")
    torch.save({"poses": torch.from_numpy(library[0]).half(), "vocab": vocab}, args.output / "atlas.pt")
    summary = {"data": args.data, "fit": len(fit["names"]), "library": len(library[0]) - 1,
               "dev_total": len(dev["coarse"]["source"]),
               "dev_aligned": len(dev["coarse"]["known_ids"]),
               "atlas_from_opposite_fold": True,
               "oof": str(args.train_oof), "coarse_dev": str(args.coarse), "v3_dev": str(args.v3)}
    (args.output / "data.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
