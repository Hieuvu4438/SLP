"""Does the term for resting arms in the training loss also pull down arms that sign? Stored validation motions along the alignment of the body. Systems that
never saw the term are the control. (CPU; rule in lab/aim/claude/brief.md)       usage: idle_pull.py <corpus> <system> [...]"""
import sys

import numpy as np
from by_path import path
from joblib import Parallel, delayed
from kin import load

c, names = sys.argv[1], sys.argv[2:]
o, b, _, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
up = (b[:, 11] - b[:, 0]).mean(0)
ax = int(np.abs(up).argmax())
tall = np.sign(up[ax]) * (b[:, 5:7, ax] - b[:, :1, ax]) * 100  # wrists above the neck, cm
L = [load(c, n) for n in names]
keep = sorted(set.intersection(*[{int(i) for i in q[3]} for q in L]) & set(at))
rng = np.random.default_rng(0)
keep = sorted(rng.permutation(keep)[:500].tolist())


def one(x, y):
    return np.array(path(x.astype(np.float64), y.astype(np.float64)))


cut = None
print(f"{c}: {len(keep)} clips; wrist of the system minus wrist of the person, height in cm, only where the person's hand is not at rest")
for n, (p, x, _, xi) in zip(names, L):
    w = {int(i): k for k, i in enumerate(xi)}
    S = np.sign(up[ax]) * (x[:, 5:7, ax] - x[:, :1, ax]) * 100
    P = Parallel(8)(delayed(one)(x[p[w[i]]:p[w[i] + 1]], b[o[at[i]]:o[at[i] + 1]]) for i in keep)
    rows, top = [], []
    for k, i in enumerate(keep):
        g, s = tall[o[at[i]]:o[at[i] + 1]], S[p[w[i]]:p[w[i] + 1]]
        for h in range(2):
            rest = (g[:, h] < -34).mean()
            a, d = g[P[k][:, 1], h], s[P[k][:, 0], h] - g[P[k][:, 1], h]
            on = a > -28
            rows.append(np.c_[np.full(on.sum(), k), np.full(on.sum(), rest), a[on], d[on], np.full(on.sum(), h)])
            if rest < 0.9:
                top.append((np.percentile(s[:, h], 90) - np.percentile(g[:, h], 90), rest))
    R, top = np.concatenate(rows), np.array(top)
    cut = np.percentile(R[:, 2], (25, 50, 75)) if cut is None else cut
    q = np.digitize(R[:, 2], cut)

    def m(f):
        v = np.array([R[f & (R[:, 0] == k), 3].mean() for k in np.unique(R[f, 0])])
        return f"{v.mean():+5.1f}+-{1.96 * v.std() / len(v) ** .5:.1f}"

    none, some = R[:, 1] == 0, R[:, 1] > 0.1
    print(f"  {n:22s} low {m(q == 0)}  .. {m(q == 1)}  .. {m(q == 2)}  highest quarter {m(q == 3)} | highest: hands never at rest {m((q == 3) & none)}, at rest > 10 % {m((q == 3) & some)}"
          f" | 90th percentile {top[:, 0].mean():+.1f}", flush=True)
