"""Count observed sentence pairs whose gloss sequences differ at one interior position."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch

from configs.experiments.morae_slp.pilot_segmental_grounding import partition
from methods.morae_slp.retrieval import normalise
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def signer_map(data, cfg, split):
    tag = "dev" if data == "phoenix" and split == "val" else split
    filename = ("phoenix14t" if data == "phoenix" else "csl_clean") + "." + tag
    with gzip.open(Path(cfg["data"]["root"]) / filename, "rb") as stream:
        return {r["name"]: str(r["signer"]) for r in pickle.load(stream)}


def counts(rows, signers):
    contexts = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for row in rows:
        caption = normalise(row["text"])
        person = signers[row["name"]]
        words = row["gloss"].split()
        for i in range(1, len(words) - 1):
            skeleton = (tuple(words[:i]), tuple(words[i + 1:]))
            contexts[skeleton][words[i]][caption].add(person)
    word_pairs, candidates = set(), 0
    sign_pair_counts = {k: 0 for k in ("every_sentence_pair", "shared_signer", "two_shared_signers")}
    context_counts = {k: set() for k in sign_pair_counts}
    contrasts = defaultdict(set)
    for skeleton, labels in contexts.items():
        for left, right in combinations(sorted(labels), 2):
            for a, a_signers in labels[left].items():
                for b, b_signers in labels[right].items():
                    if a == b:
                        continue
                    overlap = len(a_signers & b_signers)
                    trial = tuple(sorted((a, b)))
                    word_pairs.add((left, right))
                    candidates += 1
                    for k, minimum in (("every_sentence_pair", 0), ("shared_signer", 1), ("two_shared_signers", 2)):
                        if overlap >= minimum:
                            sign_pair_counts[k] += 1
                            contrasts[k].add(trial)
                            context_counts[k].add(skeleton)
    return {"clips": len(rows), "signers": len({signers[r["name"]] for r in rows}),
            "distinct_substitutions": len(word_pairs), "instances": candidates,
            "matched": {k: {"by_context": sign_pair_counts[k], "caption_pairs": len(contrasts[k]),
                            "contexts": len(context_counts[k])} for k in sign_pair_counts}}, word_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/morae_slp/receiver_oof"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    all_data = {}
    for corpus in ("phoenix", "csl"):
        cfg = load_yaml(f"configs/data/{corpus}_smplx.yaml")
        train = load_sign_smplx_split(cfg, "train").inputs
        dev = load_sign_smplx_split(cfg, "val").inputs
        train_ids = torch.load(args.root / corpus / "fit.pt", weights_only=True, mmap=True)["names"]
        v3 = torch.load(args.root / corpus / "dev.pt", weights_only=True, mmap=True)["v3"]
        d = [dev[i] for i in v3["known_ids"].tolist()]
        fit, _ = partition(train_ids, train, dev)
        train_names = {train_ids[i] for i in fit}
        t = [r for r in train if r["name"] in train_names]
        train_signers = signer_map(corpus, cfg, "train")
        dev_signers = signer_map(corpus, cfg, "val")
        a, fit_pairs = counts(t, train_signers)
        b, dev_pairs = counts(d, dev_signers)
        train_full, _ = counts(train, train_signers)
        dev_full, _ = counts(dev, dev_signers)
        all_data[corpus] = {"fit_aligned": a, "dev_aligned": b, "train_full": train_full, "dev_full": dev_full,
                            "dev_aligned_substitutions_unseen_in_fit": len(dev_pairs - fit_pairs)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_data, indent=2) + "\n")
    print({k: {s: v[s]["matched"] for s in ("fit_aligned", "dev_aligned")} for k, v in all_data.items()}, flush=True)


if __name__ == "__main__":
    main()
