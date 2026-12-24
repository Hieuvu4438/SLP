"""Where does V23 sit between trivial, retrieved and real human answers? (CPU)

free      V23 on every validation clip that has a same-sentence partner
human     the partner clip (another real performance of the same sentence), scored the same way
nearest   ground-truth motion of the most similar training sentence (character TF-IDF)
random    ground-truth motion of an unrelated validation clip with the closest length
mean      training mean pose held for the predicted number of frames
train300  V23 on training sentences
trainref  other real performances of those training sentences (CSL only)
"""

import collections
import sys

import numpy as np
import pandas as pd
import torch
from common import NAMES, OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, measure, state
from sklearn.feature_extraction.text import TfidfVectorizer

FK = None


def score(jobs):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    cache, rows = {}, []
    with torch.no_grad():
        for tag, idx, p, g in jobs:
            key = (tag[0], id(g))
            if key not in cache:
                cache = {key: state(FK, g)}
            rows.append(dict(mode=tag, idx=idx, **measure(state(FK, p), cache[key])))
    return rows


def main(c):
    va, tr = split(c), split(c, "train")
    free = load(f"{c}_free")
    jobs = []
    text = [x["text"] for x in va.inputs]
    group = collections.defaultdict(list)
    for i, t in enumerate(text):
        group[t].append(i)
    paired = [i for v in group.values() if len(v) > 1 for i in v]
    for i in paired:
        g = va.targets[i]
        jobs.append(("free_paired", i, free[i], g))
        other = [j for j in group[text[i]] if j != i][0]
        jobs.append(("human_paired", i, va.targets[other], g))
    sub = np.linspace(0, len(text) - 1, 150, dtype=int)
    vec = TfidfVectorizer(analyzer="char_wb" if c != "csl" else "char", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
    a = vec.fit_transform([x["text"] for x in tr.inputs])
    sim = vec.transform([text[i] for i in sub]) @ a.T
    lengths = np.array([len(free[i]) for i in range(len(text))])
    rng = np.random.default_rng(0)
    mean = np.mean([tr.targets[i].mean(0) for i in rng.choice(len(tr.inputs), 400, replace=False)], 0)
    for k, i in enumerate(sub):
        g = va.targets[i]
        row = sim[k].toarray().ravel()
        best = np.flatnonzero(row >= row.max() - 1e-9)
        n = int(best[0])
        jobs.append(("free_sub", i, free[i], g))
        jobs.append(("nearest", i, tr.targets[n], g))
        far = [j for j in np.argsort(np.abs(lengths - lengths[i])) if text[j] != text[i]]
        jobs.append(("random", i, va.targets[far[1]], g))
        jobs.append(("mean", i, np.repeat(mean[None], len(free[i]), 0).astype(np.float32), g))
    t300 = load(f"{c}_train300")
    s2 = load(f"{c}_s2train300") if (OUT / "pred" / f"{c}_s2train300.npz").exists() else None
    tg = collections.defaultdict(list)
    for i, x in enumerate(tr.inputs):
        tg[x["text"]].append(i)
    for i, p in t300.items():
        g = tr.targets[i]
        jobs.append(("train300", i, p, g))
        if s2:
            jobs.append(("s2train300", i, s2[i], g))
        others = [j for j in tg[tr.inputs[i]["text"]] if j != i]
        if others and c == "csl":
            jobs.append(("trainref", i, tr.targets[others[0]], g))
            if len(others) > 1:
                jobs.append(("trainref2", i, tr.targets[others[1]], g))
                # Prediction against the second and third signer of the sentence
                jobs.append(("train_vs_other", i, p, tr.targets[others[0]]))
    parts = np.array_split(np.arange(len(jobs)), 60)
    res = Parallel(n_jobs=8, backend="loky")(delayed(score)([jobs[k] for k in p]) for p in parts)
    df = pd.DataFrame([r for x in res for r in x])
    df.to_csv(OUT / f"{c}_limits.csv", index=False)
    cols = ["T", "P", "body", "hand", "body_step", "hand_step", "wrist", "rel", "so3", "tip", "tip_world", "amp", "shape_amp", "speed"]
    print(c)
    print(df.groupby("mode")[cols].mean().round(3).assign(n=df.groupby("mode").size()).to_string())


if __name__ == "__main__":
    for c in sys.argv[1:] or NAMES:
        main(c)
