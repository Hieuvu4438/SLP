"""Can a train-only text model rank held-out clips by wrist proximity?"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from probes import split


def probe(folder, corpus):
    cache = torch.load(
        f"outputs/chereme_anchor_flow/v20/cache_caget/{corpus}/train.pt",
        mmap=True,
        map_location="cpu",
        weights_only=True,
    )
    train = cache["texts"]
    val = [x["text"] for x in split(corpus).inputs]

    # Packed state, seventh 3-vector landmark is wL-wR, at every second frame.
    def close(x):
        dist = np.linalg.norm(x[:, 54:57].numpy().astype(float), axis=-1)
        return np.any((dist[1:] < 0.15) & (dist[:-1] < 0.15))

    y = np.array([close(x) for x in cache["state3d"]])
    saved = pd.read_csv(folder / f"{corpus}.csv").query("mode=='free'").sort_values("idx")
    assert np.array_equal(saved.idx, np.arange(len(val)))
    actual = saved.near_g.to_numpy() < 15
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3, sublinear_tf=True)
    model = LogisticRegression(C=1, max_iter=500).fit(vec.fit_transform(train), y)
    train_set = set(train)
    overlap = np.array([t in train_set for t in val])
    print(corpus, "train", len(y), y.mean(), "overlap", overlap.sum())
    z = np.log1p(list(map(len, train)))
    length = LogisticRegression().fit(z[:, None], y)
    for name, score in {
        "length": length.predict_proba(np.log1p(list(map(len, val)))[:, None])[:, 1],
        "text": model.predict_proba(vec.transform(val))[:, 1],
        "distance": -saved.near_p.to_numpy(),
    }.items():
        for cond in (np.ones(len(val), bool), ~overlap):
            print(
                name,
                cond.sum(),
                actual[cond].mean(),
                roc_auc_score(actual[cond], score[cond]),
                average_precision_score(actual[cond], score[cond]),
            )


if __name__ == "__main__":
    for c in ("phoenix", "csl", "how2sign"):
        probe(Path(sys.argv[1]), c)
