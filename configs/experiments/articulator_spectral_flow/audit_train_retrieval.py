"""Verify archived TF-IDF donors and report caption overlap without dev targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from methods.articulator_spectral_flow.retrieval_context import normalized_caption
from methods.text_retrieval.method import resample
from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split

from .compare_dev import index_unique, read_archive


def audit(train, dev, archived, seed, query_batch=128):
    train_text = [row["text"] for row in train.inputs]
    train_normalized = [normalized_caption(text) for text in train_text]
    train_set = set(train_normalized)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
    index = vectorizer.fit_transform(train_text)
    rng = np.random.default_rng(seed)
    report = []
    verified = 0
    for start in range(0, len(dev.inputs), query_batch):
        rows = dev.inputs[start:start + query_batch]
        matrix = (vectorizer.transform([row["text"] for row in rows]) @ index.T).toarray()
        for row, scores in zip(rows, matrix, strict=True):
            best = np.flatnonzero(scores >= scores.max() - 1e-9)
            donor = int(rng.choice(best))
            key = row["name"].replace("/", "__")
            original = np.asarray(train.targets[donor], dtype=np.float32)
            fixed = resample(original, len(archived[key]))
            if not np.array_equal(fixed, archived[key]):
                raise ValueError(f"archived retrieval output does not match train donor for {key}")
            text = normalized_caption(row["text"])
            verified += 1
            report.append({"dev_id": key, "train_donor": train.inputs[donor]["name"],
                           "tfidf_cosine": float(scores[donor]), "verbatim_in_train": text in train_set,
                           "verbatim_donor": text == train_normalized[donor]})
    sims = np.asarray([line["tfidf_cosine"] for line in report])
    return {"verified_n": verified, "train_n": len(train.inputs),
            "train_caption_groups": len(train_set), "verbatim_dev_n": sum(x["verbatim_in_train"] for x in report),
            "verbatim_donor_n": sum(x["verbatim_donor"] for x in report),
            "similarity_p10_p50_p90": np.quantile(sims, [.1, .5, .9]).tolist(),
            "rows": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, choices=("csl_smplx", "how2sign_smplx_soke", "phoenix_smplx"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = compose("text_retrieval", args.data, [])
    train, dev = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    keys = index_unique([row["name"] for row in dev.inputs])
    archive = read_archive(args.archive, keys.keys(), allow_subset=False)
    result = {"data": args.data, "seed": args.seed, "split": "val", "archive": str(args.archive),
              **audit(train, dev, archive, args.seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(args.out)
    print({k: v for k, v in result.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
