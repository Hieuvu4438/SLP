"""Predict sign identities and boundaries out of fold from frozen caption features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from configs.experiments.morae_slp.fit_rwth_timeline import Timeline, decode, fit
from configs.experiments.morae_slp.prepare_anchor_set_cache import write_cache
from methods.morae_slp.gloss import word_error_rate


def training_split(cache, ids):
    src = cache["index"][ids]
    return {"sequence": [cache["sequence"][i] for i in ids], "duration": [cache["duration"][i] for i in ids],
            "text": cache["text"][src], "valid": cache["valid"][src]}


@torch.inference_mode()
def predict(model, cache, ids, device, destination):
    for batch in torch.as_tensor(ids, dtype=torch.long).split(96):
        src = cache["index"][batch]
        text = cache["text"][src].to(device).float()
        token, duration = decode(model, model.text(text), cache["valid"][src].to(device), return_duration=True)
        for i, t, d in zip(batch.tolist(), token, duration, strict=True):
            destination[i] = {"tokens": t, "duration": d}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=4200)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, dev = (torch.load(args.cache / f"{k}.pt", weights_only=True, mmap=True) for k in ("train", "val"))
    words = max(max(len(x) for x in train["sequence"]), 24) + 3
    vocab = max(train["vocab"].values()) + 1
    query_group = [int(hashlib.sha256(r["text"].encode()).hexdigest(), 16) % 2 for r in dev["rows"]]
    train_plans = [None] * len(train["rows"])
    dev_plans = [None] * len(dev["rows"])
    runs = []
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in (0, 1):
        rows = torch.where(train["fit"] & (train["fold"] == fold))[0]
        keep = torch.where(train["fold"] != fold)[0]
        print("fit", fold, len(rows), "OOF predictions", len(keep), flush=True)
        torch.manual_seed(4382)
        network = Timeline(train["text"].shape[-1], vocab, words).to(device)
        model = fit(network, training_split(train, rows.tolist()), device, args.updates)
        predict(model, train, keep, device, train_plans)
        predict(model, dev, [i for i, f in enumerate(query_group) if f == fold], device, dev_plans)
        torch.save(model.state_dict(), args.output / f"fold{fold}.pt")
        runs.append(len(rows))
    if None in train_plans or None in dev_plans:
        raise ValueError("Some clips did not receive an out-of-fold plan")
    refs = [[train["vocab"].get(w, 1) for w in r["gloss"].split()] for r in dev["rows"]]
    out = {"updates": args.updates, "fold_counts": runs,
           "train_wer": word_error_rate([x["tokens"] for x in train_plans], [y.tolist() for y in train["sequence"]]),
           "dev_wer": word_error_rate([x["tokens"] for x in dev_plans], refs)}
    write_cache(args.output / "plans.pt", {"train": train_plans, "val": dev_plans,
                                           "train_ids": [r["name"] for r in train["rows"]],
                                           "val_ids": [r["name"] for r in dev["rows"]]})
    (args.output / "planner.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
