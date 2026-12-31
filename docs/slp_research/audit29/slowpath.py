"""How much of the slow path of a clip can be read from the sentence, and by what? (CPU; train -> validation; diagnosis)

Slow path = the first K cosines (over the whole clip, normalised time) of every joint coordinate: 12 joints of Body from the pelvis, 42 points of the hands from the wrists.
Reader: ridge in closed form on tf-idf of words + signs (cross-fitted plans), strength by 5 folds of training sentences, one for Body and one for Hands.
Then only the slow path of the control's motions is exchanged; what is faster stays that of the control.
usage: slowpath.py <corpus> <control> [other ...]"""
import json
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from iso_core import joints_of
from joblib import Parallel, delayed
from kin import HERE, load, points
from scipy.fft import dct, idct
from sklearn.feature_extraction.text import TfidfVectorizer

c, names = sys.argv[1], sys.argv[2:]
KS = (1, 2, 4, 8, 12)
KM = max(KS)
va = kit.split(c)
o, b, h, ids = load(c, "GT")


def coef(z, k=KM):
    """[T,d] -> [k,d] cosines that do not depend on the number of frames"""
    q = dct(z, axis=0, norm="forward")[:k]
    return np.pad(q, ((0, k - len(q)), (0, 0)))


def path(q, n):
    """[k,d] -> [n,d]"""
    k = min(len(q), n)
    z = np.zeros((n, q.shape[1]))
    z[:k] = q[:k]
    return idct(z, axis=0, norm="forward")


f = HERE / f"train_slow_{c}.npz"
if not f.exists():
    tr = kit.split(c, "train")

    def make(ks):
        P = points([np.asarray(tr.targets[k], np.float32)[::2] for k in ks])
        return [coef(np.concatenate((x.reshape(len(x), -1), y.reshape(len(y), -1)), 1)).astype(np.float32) for x, y in P]
    np.savez(f, q=np.stack(sum(Parallel(10)(delayed(make)(range(k, min(k + 100, len(tr.targets)))) for k in range(0, len(tr.targets), 100)), [])))
Y = np.load(f)["q"]  # [N, K, 162]
tr = kit.split(c, "train")
S = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
Tt = [r["text"] for r in tr.inputs]
Tp = [[g if isinstance(g, str) else g[0] for g in (S["unseen"].get(r["text"]) or S["train"].get(r["name"], []))] for r in tr.inputs]
Vt, Vp = [va.inputs[int(i)]["text"] for i in ids], [S["val"][int(i)] for i in ids]
sent = {t: k for k, t in enumerate(dict.fromkeys(Tt))}
fold = np.random.default_rng(0).integers(0, 5, len(sent))[[sent[t] for t in Tt]]
sub = np.arange(len(Y)) if len(Y) < 19000 else np.random.default_rng(0).choice(len(Y), 19000, replace=False)
word = dict(analyzer="char", ngram_range=(1, 3)) if c == "csl" else dict(analyzer="word", ngram_range=(1, 2))
A = Q = None
from scipy.sparse import hstack  # noqa: E402

v1, v2 = TfidfVectorizer(min_df=2, sublinear_tf=True, **word).fit(Tt), TfidfVectorizer(min_df=2, sublinear_tf=True, analyzer=lambda q: q).fit(Tp)
A = hstack((v1.transform(Tt), v2.transform(Tp))).tocsr()[sub]
Q = hstack((v1.transform(Vt), v2.transform(Vp))).tocsr()
Y, fold = Y[sub], fold[sub]
G = np.asarray((A @ A.T).todense(), np.float32)
R = np.asarray((Q @ A.T).todense(), np.float32)
guess = np.zeros((len(ids), KM, 162), np.float32)
wave = np.r_[1.0, np.full(KM - 1, 2.0)]  # power of a cosine
for tag, d in (("Body", slice(0, 36)), ("Hands", slice(36, 162))):
    for k in range(KM):  # every cosine has its own strength: a slow one can be read, a fast one is shrunk to the mean
        y = Y[:, k, d]
        best = (9e9, 0)
        for lam in (5, 15, 50, 150, 1000):
            e = 0
            for j in range(3):
                t, w = fold != j, fold == j
                m = y[t].mean(0)
                C = np.linalg.solve(G[np.ix_(t, t)] + lam * np.eye(t.sum(), dtype=np.float32), y[t] - m)
                e += ((G[np.ix_(w, t)] @ C + m - y[w]) ** 2).sum()
            best = min(best, (e / ((y[fold < 3] - y[fold < 3].mean(0)) ** 2).sum(), lam))
        m = y.mean(0)
        guess[:, k, d] = R @ np.linalg.solve(G + best[1] * np.eye(len(y), dtype=np.float32), y - m) + m
        print(f"  {tag:5s} cosine {k:2d}: {100 * (1 - best[0]):5.1f} % of the variance is read (strength {best[1]})", flush=True)
np.savez(HERE / f"slow_ridge_{c}.npz", q=guess)
r = np.arange(len(ids))
p, x, y, _ = load(c, names[0])
mine = [np.concatenate((x[p[k]:p[k + 1]].reshape(-1, 36), y[p[k]:p[k + 1]].reshape(-1, 126)), 1).astype(np.float64) for k in r]
own = np.stack([coef(z) for z in mine])
true = np.stack([coef(np.concatenate((b[o[k]:o[k + 1]].reshape(-1, 36), h[o[k]:o[k + 1]].reshape(-1, 126)), 1).astype(np.float64)) for k in r])
src = {"ridge": guess.astype(np.float64), "half ridge": (guess + own) / 2}
for n in names[1:]:
    q, u, v = joints_of(c, n, ids)
    src[n.split("/")[-1]] = np.stack([coef(np.concatenate((u[q[k]:q[k + 1]].reshape(-1, 36), v[q[k]:q[k + 1]].reshape(-1, 126)), 1).astype(np.float64)) for k in r])
src["true"] = true
for k in range(KM):
    var = ((true[:, k] - true[:, k].mean(0)) ** 2)
    print(f"  validation, cosine {k:2d}: variance explained, Body / Hands: " + "  ".join(f"{n} {100 * (1 - ((q[:, k] - true[:, k]) ** 2)[:, :36].sum() / var[:, :36].sum()):.0f}/{100 * (1 - ((q[:, k] - true[:, k]) ** 2)[:, 36:].sum() / var[:, 36:].sum()):.0f}" for n, q in [("control", own), *src.items()] if n != "true"), flush=True)
base = None
for n, K in [("control", 0)] + [(n, K) for n in src for K in KS]:
    Z = mine if K == 0 else [z + path((src[n] - own)[k, :K], len(z)) for k, z in enumerate(mine)]
    z = np.concatenate(Z).astype(np.float32)
    s = body_hands(pairs(z[:, :36].reshape(-1, 12, 3), z[:, 36:].reshape(-1, 2, 21, 3), p, b, h, o, r, r))
    base = s if base is None else base
    d = s - base
    e = 1.96 * d.std(0) / len(d) ** .5
    print(f"  {n:34s} {K:2d} cosines from it: {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}  ({d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f})", flush=True)
