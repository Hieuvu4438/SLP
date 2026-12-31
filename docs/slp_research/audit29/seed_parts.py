"""Where do two seeds of the same recipe differ? Stored validation motions. The other seed is given, clip by clip, the length, the amplitude and the mean posture
of the first; the official score tells how much of the gap closes. (CPU, diagnosis; rule in lab/more/claude/brief.md)    usage: seed_parts.py <corpus> <seed 0> <other> [...]"""
import sys

import numpy as np
from fast import body_hands, pairs
from kin import load

c, names = sys.argv[1], sys.argv[2:]
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
L = [load(c, n) for n in names]
keep = sorted(set.intersection(*[{int(i) for i in q[3]} for q in L]) & set(at))


def clips(q):
    p, x, y, i = q
    w = {int(k): u for u, k in enumerate(i)}
    return [np.concatenate((x[p[w[k]]:p[w[k] + 1]].reshape(-1, 12, 3), y[p[w[k]]:p[w[k] + 1]].reshape(-1, 42, 3)), 1).astype(np.float64) for k in keep]


def score(X, Y=None):
    z = np.concatenate(X).astype(np.float32)
    off = np.cumsum([0] + [len(v) for v in X])
    r = np.arange(len(X))
    if Y is None:
        return body_hands(pairs(z[:, :12], z[:, 12:].reshape(-1, 2, 21, 3), off, b, h, o, r, np.array([at[k] for k in keep])))
    w = np.concatenate(Y).astype(np.float32)
    return body_hands(pairs(z[:, :12], z[:, 12:].reshape(-1, 2, 21, 3), off, w[:, :12], w[:, 12:].reshape(-1, 2, 21, 3), np.cumsum([0] + [len(v) for v in Y]), r, r))


def stretch(v, n):
    t = np.linspace(0, len(v) - 1, n)
    a = np.floor(t).astype(int).clip(0, max(len(v) - 2, 0))
    f = (t - a)[:, None, None]
    return v[a] * (1 - f) + v[np.minimum(a + 1, len(v) - 1)] * f


def size(v, s):
    return np.sqrt(((v[:, s] - v[:, s].mean(0)) ** 2).sum(-1).mean())


BODY, HAND = slice(0, 12), slice(12, 54)
X0 = clips(L[0])
s0 = score(X0)
T = sum(o[at[k] + 1] - o[at[k]] for k in keep)
print(f"{c}: {len(keep)} clips   {names[0]}: {s0[:, 0].mean():.3f} {s0[:, 1].mean():.3f}   length {sum(map(len, X0)) / T:.3f}")
for n, q in zip(names[1:], L[1:]):
    X = clips(q)
    s = score(X)
    g = (s - s0).mean(0)
    far = score(X, X0).mean(0)
    amp = [np.mean([size(v, k) / max(size(w, k), 1e-6) for v, w in zip(X, X0)]) for k in (BODY, HAND)]
    print(f"  {n}: {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}  ({g[0]:+.3f} {g[1]:+.3f})  length {sum(map(len, X)) / T:.3f}  amplitude against the first {amp[0]:.2f} {amp[1]:.2f}  distance to the first {far[0]:.3f} {far[1]:.3f}")
    A = [stretch(v, len(w)) for v, w in zip(X, X0)]
    B, C = [], []
    for v, w in zip(A, X0):
        z, y = v.copy(), v.copy()
        for k in (BODY, HAND):
            m = v[:, k].mean(0)
            z[:, k] = m + (v[:, k] - m) * size(w, k) / max(size(v, k), 1e-6)
            y[:, k] = v[:, k] - m + w[:, k].mean(0)
        B.append(z)
        C.append(y)
    M = [(v + w) / 2 for v, w in zip(A, X0)]
    for tag, Z in (("its length", A), ("its length and amplitude", B), ("its length and mean posture", C), ("mean of both seeds", M)):
        d = score(Z) - s0
        e = 1.96 * d.std(0) / len(d) ** .5
        print(f"     with {tag:30s} {d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f}")
