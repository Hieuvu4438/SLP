"""Separate lexical coverage and time placement, with two train/external reference decoders."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.fit_rwth_timeline import rasterize
from methods.morae_slp.gloss import word_error_rate
from methods.morae_slp.retrieval import TextIndex


def measures(seqs, paths, truth, reference):
    valid = truth >= 0
    has_word = np.stack([np.isin(q, s) for q, s in zip(truth, seqs, strict=True)])
    missing, surplus, kept = [], [], []
    for wanted, forecast in zip(reference, seqs, strict=True):
        a, b = Counter(wanted), Counter(forecast)
        missing.append(sum((a - b).values()))
        surplus.append(sum((b - a).values()))
        kept.append(sum((a & b).values()))
    denom = sum(map(len, reference))
    return {"wer": word_error_rate(seqs, reference), "bag_recall": sum(kept) / denom,
            "bag_missing": sum(missing) / denom, "bag_surplus": sum(surplus) / denom,
            "average_words": float(np.mean(list(map(len, seqs)))),
            "frame_match": float((paths[valid] == truth[valid]).mean()),
            "frame_word_exists_in_sequence": float(has_word[valid].mean())}


def plans(tokens, intervals=None):
    if intervals is None:
        intervals = [np.ones(len(t)) for t in tokens]
    return np.stack([rasterize(t, dur) for t, dur in zip(tokens, intervals, strict=True)])


def confidence(paths, truth):
    hits, confidence_scores = [], []
    for options, ref in zip(paths, truth, strict=True):
        for output, y in zip(options.T, ref, strict=True):
            if y < 0:
                continue
            word, vote = np.unique(output, return_counts=True)
            rank = int(vote.argmax())
            hits.append(word[rank] == y)
            confidence_scores.append(vote[rank] / len(output))
    out = {}
    scores = np.array(confidence_scores)
    for bound in (.0, .25, .5, .75, 1.):
        chosen = scores >= bound
        out[str(bound)] = {"coverage": float(chosen.mean()), "top1": (
            float(np.asarray(hits)[chosen].mean()) if chosen.any() else None)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    train, val = [torch.load(args.cache / f"{s}.pt", weights_only=True, map_location="cpu")
                  for s in ("train", "val")]
    base = torch.load(args.plans / "val_plans.pt", weights_only=True, map_location="cpu")
    truth = val["dense"].numpy()
    reference = [z.tolist() for z in val["sequence"]]
    ids = [r["name"] for r in val["rows"]]
    if ids != base["ids"] or val["vocab"] != base["vocab"]:
        raise ValueError("Different validation manifest or vocabulary")
    exact = (truth >= 0).all(-1)
    matches = (base["sampled"].numpy()[exact] == truth[exact, None])
    out = {
        "direct": measures(base["sequence"], base["greedy"].numpy(), truth, reference),
        "sampled_modal_confidence": confidence(base["sampled"].numpy(), truth),
        "oracle_best_complete_sample": float(matches.mean(-1).max(1).mean()),
        "oracle_best_sample_independently_per_frame": float(matches.any(1).mean()),
        "reference_words_per_clip": float(np.mean(list(map(len, reference)))),
    }
    index = TextIndex([x["text"] for x in train["rows"]])
    text = [x["text"] for x in val["rows"]]
    near = index.query(text, 1).flatten()
    seqs = [train["sequence"][i].tolist() for i in near]
    out["nearest_caption_uniform"] = measures(seqs, plans(seqs), truth, reference)
    out["exact_caption_duplicates"] = int(index.duplicate_of_train(text).sum())
    if args.external:
        records = dict(line.split(":", 1) for line in args.external.read_text().splitlines())
        if set(records) != set(ids):
            raise ValueError("External predictions are missing dev clips or contain extra IDs")
        words = {word.casefold(): k for k, word in enumerate(val["vocab"])}
        seqs = [[words.get(word.casefold(), 1) for word in records[n].split()] for n in ids]
        raster = plans(seqs)
        stat = measures(seqs, raster, truth, reference)
        stat["unk_prediction_fraction"] = sum(s.count(1) for s in seqs) / sum(map(len, seqs))
        out["signspark_published_uniform"] = stat
        torch.save({"ids": ids, "vocab": val["vocab"], "paths": torch.from_numpy(raster).short()},
                   args.output.with_name("signspark_plans.pt"))
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
