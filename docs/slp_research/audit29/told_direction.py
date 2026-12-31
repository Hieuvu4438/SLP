"""Can the direction of the hands be read from the sentence, beyond what Residual reads? Stored validation motions; only a rotation of each hand about its
wrist, so the body stays a body. (CPU; ridge learned on training clips; thresholds in lab/source/claude/brief.md)
usage: told_direction.py <corpus> <stored system>"""
import json
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import HERE, load, points
from pieces import turn
from scipy.fft import dct, idct
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

c, name = sys.argv[1], sys.argv[2]
KM, MOST = 4, 12000


def coef(z):
    q = dct(z, axis=0, norm="forward")[:KM]
    return np.pad(q, ((0, KM - len(q)), (0, 0)))


def path(q, n):
    z = np.zeros((n, q.shape[1]))
    z[:min(len(q), n)] = q[:n]
    return idct(z, axis=0, norm="forward")


va, tr = kit.split(c), kit.split(c, "train")
sub = np.sort(np.random.default_rng(0).permutation(len(tr.targets))[:MOST])
f = HERE / f"train_hands_{c}.npz"
if not f.exists():
    def make(ks):
        return [coef(h.reshape(len(h), -1).astype(np.float64)).astype(np.float32) for _, h in points([np.asarray(tr.targets[k], np.float32)[::3] for k in ks])]
    np.savez(f, q=np.stack(sum(Parallel(10)(delayed(make)(sub[k:k + 80]) for k in range(0, len(sub), 80)), [])))
Y = np.load(f)["q"].astype(np.float32)
S = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
o, b, h, ids = load(c, "GT")
Tt = [tr.inputs[int(k)]["text"] for k in sub]
Tp = [[g if isinstance(g, str) else g[0] for g in (S["unseen"].get(tr.inputs[int(k)]["text"]) or S["train"].get(tr.inputs[int(k)]["name"], []))] for k in sub]
Vt, Vp = [va.inputs[int(i)]["text"] for i in ids], [S["val"][int(i)] for i in ids]
word = dict(analyzer="char", ngram_range=(1, 3)) if c == "csl" else dict(analyzer="word", ngram_range=(1, 2))
v1, v2 = TfidfVectorizer(min_df=2, sublinear_tf=True, **word).fit(Tt), TfidfVectorizer(min_df=2, sublinear_tf=True, analyzer=lambda q: q).fit(Tp)
A, Q = hstack((v1.transform(Tt), v2.transform(Tp))).tocsr(), hstack((v1.transform(Vt), v2.transform(Vp))).tocsr()
G, R = np.asarray((A @ A.T).todense(), np.float32), np.asarray((Q @ A.T).todense(), np.float32)
sent = {t: k for k, t in enumerate(dict.fromkeys(Tt))}
fold = np.random.default_rng(0).integers(0, 4, len(sent))[[sent[t] for t in Tt]]
guess = np.zeros((len(ids), KM, 126))
w, t = fold == 0, fold != 0
e, U = np.linalg.eigh(G[np.ix_(t, t)])
E, V = np.linalg.eigh(G)
for k in range(KM):
    y = Y[:, k]
    m = y[t].mean(0)
    P = U.T @ (y[t] - m)
    err = {a: ((G[np.ix_(w, t)] @ (U @ (P / (e + a)[:, None])) + m - y[w]) ** 2).sum() / ((y[w] - m) ** 2).sum() for a in (3, 10, 30, 100, 1000)}
    a = min(err, key=err.get)
    m = y.mean(0)
    guess[:, k] = R @ (V @ ((V.T @ (y - m)) / (E + a)[:, None])) + m
    print(f"  cosine {k}: {100 * (1 - err[a]):.1f} % of the variance read on training sentences kept apart (strength {a})", flush=True)
p, xb, x, xi = load(c, name)
at = {int(i): u for u, i in enumerate(ids)}
J = np.array([at[int(i)] for i in xi])
r = np.arange(len(J))
mine = [x[p[k]:p[k + 1]].reshape(-1, 126).astype(np.float64) for k in r]
own = np.stack([coef(z) for z in mine])
real = np.stack([coef(h[o[u]:o[u + 1]].reshape(-1, 126).astype(np.float64)) for u in J])
mean = np.repeat(Y.mean(0)[None].astype(np.float64), len(J), 0)


def turned(aim, n):
    """every hand turned as its own slow path would have to turn to come closest to the aim"""
    out = []
    for k, z in enumerate(mine):
        a, g = path(own[k, :n], len(z)), path(aim[k, :n], len(z))
        a, g = (q.reshape(-1, 2, 21, 3) for q in (a, g))
        out.append(z.reshape(-1, 2, 21, 3) @ turn(np.einsum("thki,thkj->thij", a, g)))
    return np.concatenate(out).astype(np.float32)


def report(tag, n, X, keep=r):
    s = body_hands(pairs(xb.astype(np.float32), X, p, b, h, o, keep, J[keep]))[:, 1]
    s0 = base[keep]
    d = s - s0
    sp = np.mean([np.linalg.norm(np.diff(X[p[k]:p[k + 1]], axis=0), axis=-1).mean() / max(np.linalg.norm(np.diff(h[o[J[k]]:o[J[k] + 1]], axis=0), axis=-1).mean(), 1e-6) for k in keep])
    print(f"  {tag:26s} {n} cosines  Hands {s.mean():.3f}  ({d.mean():+.3f}+-{1.96 * d.std() / len(d) ** .5:.3f})  clips {len(keep)}  finger speed {sp:.2f}", flush=True)


base = body_hands(pairs(xb.astype(np.float32), x.astype(np.float32), p, b, h, o, r, J))[:, 1]
report("own", 0, x.astype(np.float32))
for n in (1, 4):
    G2 = guess[J]
    report("half (the question)", n, turned((own + G2) / 2, n))
    report("half, another sentence", n, turned((own + np.roll(G2, 1, 0)) / 2, n))
    report("all of it", n, turned(G2, n))
    report("half constant", n, turned((own + mean) / 2, n))
    report("half true", n, turned((own + real) / 2, n))
    if c == "csl":
        same = {}
        for u, k in enumerate(J):
            same.setdefault(Vt[k], []).append(u)
        who = np.array([next((v for v in same[Vt[k]] if v != u), -1) for u, k in enumerate(J)])
        keep = np.flatnonzero(who >= 0)
        if len(keep) > 20:
            aim = own.copy()
            aim[keep] = (own[keep] + real[who[keep]]) / 2
            report("half, a second person", n, turned(aim, n), keep)
            aim[keep] = (own[keep] + guess[J][keep]) / 2
            report("half, on the same clips", n, turned(aim, n), keep)
