"""Are rare words spelled by hand, does the sentence announce it, and how much of the Hands cost falls there? (CPU, validation, real clips)

A frame looks like spelling when one hand is above its elbow, its wrist slower and its fingers faster than the corpus median, for at least 0.3 s.
There are no labels of spelling here; German and Chinese signing serve as controls.   usage: spelling.py <corpus> <stored system>
"""
import re
import sys
from collections import Counter

import kit
import numpy as np
from kin import load
from numba import njit, prange

FPS = {"phoenix": 25, "csl": 30, "how2sign": 24}
c, sysname = sys.argv[1], sys.argv[2]


@njit(cache=True)
def share(X, Y, flag):
    """cost of the official alignment of one hand: total, and on the flagged frames of the real clip"""
    n, m = len(X), len(Y)
    C, D = np.zeros((n, m)), np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(n):
        for j in range(m):
            for q in range(X.shape[1]):
                C[i, j] += np.sqrt(((X[i, q] - Y[j, q]) ** 2).sum()) / X.shape[1]
            D[i + 1, j + 1] = C[i, j] + min(D[i, j], D[i, j + 1], D[i + 1, j])
    i, j, a, b = n, m, 0.0, 0.0
    while i > 0 and j > 0:
        a += C[i - 1, j - 1]
        if flag[j - 1]:
            b += C[i - 1, j - 1]
        d, u, v = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
        if d <= u and d <= v:
            i, j = i - 1, j - 1
        elif u <= v:
            i -= 1
        else:
            j -= 1
    return a, b


@njit(parallel=True, cache=True)
def shares(X, xo, Y, yo, F, K, J):
    out = np.zeros((len(K), 2, 2))
    for p in prange(len(K)):
        for s in range(2):
            x, y = slice(xo[K[p]], xo[K[p] + 1]), slice(yo[J[p]], yo[J[p] + 1])
            out[p, s] = share(X[x][:, s], Y[y][:, s], F[y][:, s])
    return out


def smooth(v, w=5):
    return np.convolve(np.pad(v, w // 2, mode="edge"), np.ones(w) / w, "valid") if len(v) >= w else v


def runs(f, least):
    e = np.flatnonzero(np.diff(np.r_[0, f.astype(int), 0]))
    g = np.zeros(len(f), bool)
    for a, b in zip(e[::2], e[1::2]):
        g[a:b] = b - a >= least
    return g


va, tr = kit.split(c), kit.split(c, "train")
o, b, h, ids = load(c, "GT")
up = np.sign((b[:, 11] - b[:, 0]).mean(0))  # nose above neck gives the direction of up
ax = int(np.abs((b[:, 11] - b[:, 0]).mean(0)).argmax())
U = len(ids)
W, G, H = (np.zeros((len(b), 2)) for _ in range(3))
for u in range(U):
    r = slice(o[u], o[u + 1])
    for s in range(2):
        d = np.linalg.norm(np.diff(b[r][:, 5 + s], axis=0, prepend=b[r][:1, 5 + s]), axis=-1)
        g = np.linalg.norm(np.diff(h[r][:, s], axis=0, prepend=h[r][:1, s]), axis=-1).mean(-1)
        W[r, s], G[r, s], H[r, s] = smooth(d), smooth(g), up[ax] * (b[r][:, 5 + s, ax] - b[r][:, 3 + s, ax])
high = H > 0
mw, mg = np.median(W[high]), np.median(G[high])
F = np.zeros_like(high)
for u in range(U):
    r = slice(o[u], o[u + 1])
    for s in range(2):
        F[r, s] = runs(high[r, s] & (W[r, s] < mw) & (G[r, s] > mg), round(0.3 * FPS[c]))
words = (lambda t: list(t)) if c == "csl" else (lambda t: re.findall(r"[^\W\d_]+", t.lower()))
seen = Counter(w for x in tr.inputs for w in words(x["text"]))
rare = np.array([sum(len(w) for w in words(va.inputs[int(i)]["text"]) if seen[w] < 5) for i in ids], float)
usual = np.array([sum(len(w) for w in words(va.inputs[int(i)]["text"]) if seen[w] >= 5) for i in ids], float)
sec = np.diff(o) / FPS[c]
y = np.array([F[o[u]:o[u + 1]].any(1).sum() for u in range(U)]) / FPS[c]
Z = np.c_[rare, usual, sec, np.ones(U)]
fit = lambda k: np.linalg.lstsq(Z[k], y[k], rcond=None)[0]  # noqa: E731
rng = np.random.default_rng(0)
B = np.stack([fit(rng.integers(0, U, U)) for _ in range(2000)])
lo, hi = np.percentile(np.c_[B, B[:, 0] - B[:, 1]], (2.5, 97.5), axis=0)
w = fit(np.arange(U))
print(f"{c}: {U} clips; time that looks like spelling {y.sum() / sec.sum():.3f} of all; clips with rare words {np.mean(rare > 0):.2f}, letters there {rare[rare > 0].mean():.1f}")
print(f"   seconds per letter: rare words {w[0]:+.4f} [{lo[0]:+.4f}; {hi[0]:+.4f}]   usual words {w[1]:+.4f} [{lo[1]:+.4f}; {hi[1]:+.4f}]   difference [{lo[4]:+.4f}; {hi[4]:+.4f}]")
xo, _, xh, xi = load(c, sysname)
at = {int(i): u for u, i in enumerate(ids)}
K = np.arange(len(xi))
J = np.array([at[int(i)] for i in xi])
S = shares(xh.astype(np.float32), xo, h.astype(np.float32), o, F, K, J)
t = S.sum((0, 1))
print(f"   {sysname}: Hands {S[:, :, 0].sum(1).mean() / 2:.3f}; share of it on those frames {t[1] / t[0]:.3f}, of the frames themselves {F.mean():.3f}")
k = rare[J] > 0
v = S[:, :, 0].sum(1) / 2
print(f"   Hands per second: clips with rare words {v[k].sum() / sec[J][k].sum():.3f}, without {v[~k].sum() / sec[J][~k].sum():.3f}")
