"""Wrong content or wrong rhythm? ORACLE retiming of stored outputs (CSL validation, no training).

Every output is stretched in time by a smooth monotone map that is read off its own alignment with the real clip (body + both hands, joint
path), with one knot per `gap` real frames, and has the length of the real clip afterwards. A sign lasts about 16-20 frames, so gap 16 gives
every sign its true duration but changes no pose. What is left is content. The same help is given to another person and to a wrong sentence.
usage: retime.py <corpus> <gap,gap,..> <system> ...    "person" = another signer, "x:<system>" = that system's output for another sentence
"""
import collections
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load
from signer_text import val_signers

from slp.evaluation.metrics import dtw_path


def warp(B, H, b, h, gaps):
    f = lambda x: np.concatenate((x[0], x[1].reshape(len(x[1]), -1, 3)), 1).astype(np.float64)
    X, Y = f((B, H)), f((b, h))
    w = np.r_[np.full(B.shape[1], 1 / B.shape[1]), np.full(42, 1 / 42)]
    q = np.zeros((len(X), len(Y)))
    for j in range(X.shape[1]):
        q += w[j] * np.sqrt(((X[:, None, j] - Y[None, :, j]) ** 2).sum(-1))
    a, r = dtw_path(q)
    m = np.bincount(r, a) / np.bincount(r)  # mean output frame per real frame
    out = []
    for g in gaps:
        if g == 0:
            at = np.linspace(0, len(B) - 1, len(b))  # true length only
        else:
            k = np.unique(np.linspace(0, len(b) - 1, max(2, round(len(b) / g) + 1)).round().astype(int))
            v = np.array([m[max(0, i - g // 4): i + g // 4 + 1].mean() for i in k])
            v[0], v[-1] = 0, len(B) - 1
            at = np.interp(np.arange(len(b)), k, np.maximum.accumulate(v))
        lo = np.floor(at).astype(int); hi = np.minimum(lo + 1, len(B) - 1); u = (at - lo)[:, None, None]
        out.append(((B[lo] * (1 - u) + B[hi] * u).astype(np.float32), (H[lo] * (1 - u[..., None]) + H[hi] * u[..., None]).astype(np.float32)))
    return out


c, gaps, names = sys.argv[1], [int(g) for g in sys.argv[2].split(",")], sys.argv[3:]
va = kit.split(c)
o, b, h, ids = load(c, "GT")
real = {int(i): (b[o[u]:o[u + 1]], h[o[u]:o[u + 1]]) for u, i in enumerate(ids)}
who, by = list(val_signers(c, [x["name"] for x in va.inputs])), collections.defaultdict(list)
for i, x in enumerate(va.inputs):
    by[x["text"]].append(i)
two = {i: next((j for j in by[x["text"]] if who[j] != who[i]), None) for i, x in enumerate(va.inputs)}
I = [i for i in two if two[i] is not None]
rng = np.random.default_rng(0)
print(f"{c}: {len(I)} clips that another signer signed too", flush=True)
for name in names:
    if name == "person":
        P = {i: real[two[i]] for i in I}
    else:
        p, x, y, own = load(c, name.removeprefix("x:"))
        Q = {int(i): (x[p[u]:p[u + 1]], y[p[u]:p[u + 1]]) for u, i in enumerate(own)}
        P = {i: Q[i] for i in I}
        if name.startswith("x:"):  # the nearest length among other sentences, not always the same one
            P = {i: Q[min((j for j in rng.permutation(list(Q))[:200] if va.inputs[j]["text"] != va.inputs[i]["text"]), key=lambda j: abs(len(Q[j][0]) - len(Q[i][0])))] for i in I}
    W = Parallel(12)(delayed(warp)(*P[i], *real[i], gaps) for i in I)
    row = [("as told", [P[i] for i in I])] + [("true length" if g == 0 else f"knot / {g}", [w[k] for w in W]) for k, g in enumerate(gaps)]
    base = None
    for lab, M in row:
        off = np.cumsum([0] + [len(m[0]) for m in M])
        s = body_hands(pairs(np.concatenate([m[0] for m in M]), np.concatenate([m[1] for m in M]), off, b, h, o, np.arange(len(I)), np.array([list(ids).index(i) for i in I])))
        base = s if base is None else base
        print(f"   {name:24s} {lab:12s} Body {s[:, 0].mean():.3f} ({(s - base)[:, 0].mean():+.3f})  Hands {s[:, 1].mean():.3f} ({(s - base)[:, 1].mean():+.3f})", flush=True)
