"""Does the big network guess the mean posture of a clip worse than a plain, strongly shrunk regression from the sentence? (CPU; train -> validation)

Mean posture = the mean over the frames of the 12 joints of DTW-JPE Body (36 numbers). It is the largest single part of Body.
Regression: ridge (dual, strength chosen by 5 folds of training sentences) from words / signs of the plan as tf-idf, or from the mean word vector.
Rows: the distance of the guessed mean posture to the true one, then Body when only this offset is exchanged in the motions of the control (one shift per clip).
usage: posture.py <corpus> <control> [others: name or /dev/shm npz of poses ...]"""
import json
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from iso_core import joints_of
from joblib import Parallel, delayed
from kin import HERE, load, points
from sklearn.feature_extraction.text import TfidfVectorizer

c, names = sys.argv[1], sys.argv[2:]
va = kit.split(c)
o, b, h, ids = load(c, "GT")
f = HERE / f"train_posture_{c}.npz"
if not f.exists():
    tr = kit.split(c, "train")

    def mean(ks):
        P = [np.asarray(tr.targets[k], np.float32)[::4] for k in ks]
        return [(q.mean(0), np.linalg.norm(q[:, 5:7].std(0), axis=-1), len(p)) for p, (q, _) in zip(P, points(P))]
    R = sum(Parallel(10)(delayed(mean)(range(k, min(k + 100, len(tr.targets)))) for k in range(0, len(tr.targets), 100)), [])
    np.savez(f, m=np.stack([r[0] for r in R]), a=np.stack([r[1] for r in R]), n=np.array([r[2] for r in R]))
Y = np.load(f)["m"].reshape(-1, 36)
S = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
tr = kit.split(c, "train")
key = {r["name"]: k for k, r in enumerate(tr.inputs)}
Tt = [r["text"] for r in tr.inputs]
Tp = [[g if isinstance(g, str) else g[0] for g in (S["unseen"].get(r["text"]) or S["train"].get(r["name"], []))] for r in tr.inputs]
Vt = [va.inputs[int(i)]["text"] for i in ids]
Vp = [S["val"][int(i)] for i in ids]
G = np.stack([b[o[k]:o[k + 1]].mean(0) for k in range(len(ids))]).reshape(-1, 36)
far = lambda A: np.linalg.norm((A - G).reshape(-1, 12, 3), axis=-1).mean(1)  # noqa: E731
scale = 100 if G.std() < 3 else 1
zh = c == "csl"
word = dict(analyzer="char", ngram_range=(1, 3)) if zh else dict(analyzer="word", ngram_range=(1, 2))
feat = {
    "words": lambda: [TfidfVectorizer(min_df=2, sublinear_tf=True, **word).fit(Tt), Tt, Vt],
    "signs": lambda: [TfidfVectorizer(min_df=2, sublinear_tf=True, analyzer=lambda q: q).fit(Tp), Tp, Vp],
}
# clips of one sentence are one observation with less noise: folds never split a sentence
sent = {t: k for k, t in enumerate(dict.fromkeys(Tt))}
fold = np.random.default_rng(0).integers(0, 5, len(sent))[[sent[t] for t in Tt]]
guess = {"constant": np.repeat(Y.mean(0)[None], len(G), 0)}
for n, make in feat.items():
    v, a, q = make()
    A, Q = v.transform(a), v.transform(q)
    sub = np.arange(len(Y)) if len(Y) < 20000 else np.random.default_rng(0).choice(len(Y), 20000, replace=False)
    A, y, fo = A[sub], Y[sub], fold[sub]
    K = np.asarray((A @ A.T).todense(), np.float32)
    best = None
    for lam in (3, 10, 30, 100, 300):
        e = 0
        for j in range(5):
            t, w = fo != j, fo == j
            m = y[t].mean(0)
            C = np.linalg.solve(K[np.ix_(t, t)] + lam * np.eye(t.sum(), dtype=np.float32), (y[t] - m).astype(np.float32))
            e += np.linalg.norm((K[np.ix_(w, t)] @ C + m - y[w]).reshape(-1, 12, 3), axis=-1).sum() / 12
        e /= len(y)
        best = min(best or (9e9, 0), (e, lam))
    m = y.mean(0)
    C = np.linalg.solve(K + best[1] * np.eye(len(y), dtype=np.float32), (y - m).astype(np.float32))
    guess[f"ridge on {n} ({best[1]})"] = np.asarray(Q @ (A.T @ C)) + m
    print(f"  {n}: strength {best[1]}, error on kept-apart training sentences {best[0] * scale:.3f}", flush=True)
r = np.arange(len(ids))
p, x, y, own = load(c, names[0])
mine = np.stack([x[p[k]:p[k + 1]].mean(0) for k in r]).reshape(-1, 36)
guess[names[0]] = mine
for n in names[1:]:
    q, u, _ = joints_of(c, n, ids)
    guess[n.split("/")[-1]] = np.stack([u[q[k]:q[k + 1]].mean(0) for k in r]).reshape(-1, 36)
last = [k for k in guess if k.startswith("ridge")]
guess["mean of the ridges"] = sum(guess[k] for k in last) / len(last)
guess["half network, half ridges"] = (mine + guess["mean of the ridges"]) / 2
guess["true"] = G
base = None
for n, m in [(names[0], mine)] + [(k, v) for k, v in guess.items() if k != names[0]]:
    z = np.concatenate([x[p[k]:p[k + 1]] + (m[k] - mine[k]).reshape(12, 3).astype(np.float32) for k in r])
    s = body_hands(pairs(z, y, p, b, h, o, r, r))[:, 0]
    base = s if base is None else base
    d = s - base
    print(f"  {n:36s} posture off by {far(m).mean() * scale:.3f}   Body with this posture {s.mean():.3f} ({d.mean():+.3f}+-{1.96 * d.std() / len(d) ** .5:.3f})", flush=True)
