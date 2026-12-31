"""Would more clips of the same kind let the sentence tell more about the slow path of the hands? Learning curve of the ridge reader of told_direction.py on
training clips, tested on training sentences kept apart. (CPU; rule in lab/source/claude/brief.md)      usage: more_clips.py <corpus>"""
import json
import sys

import kit
import numpy as np
from kin import HERE
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

c = sys.argv[1]
tr = kit.split(c, "train")
sub = np.sort(np.random.default_rng(0).permutation(len(tr.targets))[:12000])  # the clips of train_hands_<corpus>.npz
Y = np.load(HERE / f"train_hands_{c}.npz")["q"].astype(np.float32)
S = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
T = [tr.inputs[int(k)]["text"] for k in sub]
P = [[g if isinstance(g, str) else g[0] for g in (S["unseen"].get(tr.inputs[int(k)]["text"]) or S["train"].get(tr.inputs[int(k)]["name"], []))] for k in sub]
sent = {t: k for k, t in enumerate(dict.fromkeys(T))}
sid = np.array([sent[t] for t in T])
word = dict(analyzer="char", ngram_range=(1, 3)) if c == "csl" else dict(analyzer="word", ngram_range=(1, 2))
PARTS, STRENGTH = (1 / 8, 1 / 4, 1 / 2, 1), (3, 10, 30, 100, 300, 1000)
out = np.zeros((5, len(PARTS), 4))
count = np.zeros(len(PARTS))
for rep in range(5):
    order = np.random.default_rng(rep).permutation(len(sent))
    rank = order[sid] / len(sent)
    test = np.flatnonzero(rank < 0.15)
    tune = np.flatnonzero((rank >= 0.15) & (rank < 0.25))
    for f, part in enumerate(PARTS):  # whole sentences are added, never further clips of a known one
        fit = np.flatnonzero((rank >= 0.25) & (rank < 0.25 + 0.75 * part))
        count[f] = len(fit)
        v1, v2 = TfidfVectorizer(min_df=2, sublinear_tf=True, **word), TfidfVectorizer(min_df=2, sublinear_tf=True, analyzer=lambda q: q)
        A = hstack((v1.fit_transform([T[k] for k in fit]), v2.fit_transform([P[k] for k in fit]))).tocsr()
        ask = np.r_[tune, test]
        Q = hstack((v1.transform([T[k] for k in ask]), v2.transform([P[k] for k in ask]))).tocsr()
        e, U = np.linalg.eigh(np.asarray((A @ A.T).todense(), np.float32))
        R = np.asarray((Q @ A.T).todense(), np.float32) @ U
        for q in range(4):
            y = Y[:, q]
            m = y[fit].mean(0)
            p = U.T @ (y[fit] - m)
            pred = [R @ (p / (e + a)[:, None]) + m for a in STRENGTH]
            best = min(range(len(pred)), key=lambda i: ((pred[i][:len(tune)] - y[tune]) ** 2).sum())
            out[rep, f, q] = 100 * (1 - ((pred[best][len(tune):] - y[test]) ** 2).sum() / ((y[test] - y[test].mean(0)) ** 2).sum())
print(f"{c}: {len(sub)} clips, {len(sent)} sentences; variance of the hands read on sentences kept apart, %, mean of 5 draws (spread)")
for f, part in enumerate(PARTS):
    print(f"   {count[f]:6.0f} clips  " + "  ".join(f"cosine {q} {out[:, f, q].mean():5.1f} ({out[:, f, q].std():.1f})" for q in range(4)))
d = out[:, -1] - out[:, -2]
print("   half -> all: " + "  ".join(f"cosine {q} {d[:, q].mean():+.1f} ({d[:, q].std():.1f})" for q in range(4)))
