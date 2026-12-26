"""What does an error of the plan cost? Per validation clip: motion from a predicted plan against motion from the true one. (CPU, diagnosis with ORACLE)

usage: plan_cost.py <corpus> <run>        needs the runs <run>, <run>_glossplan and <run>_oracle
"""

import json
import sys
from collections import Counter

import numpy as np

c, run = sys.argv[1:3]
P = {k: json.load(open(f"outputs/caf_improve/plans/{c}{k}.json"))["val"] for k in ("", "_glossplan", "_oracle")}
R = {k: np.load(f"outputs/caf_improve/pred/{c}_{run}{k}_clips.npz") for k in P}


def errors(p, t):
    """(replaced, missing, extra, at another place) of the cheapest edit path; the last are signs that are there, but not aligned"""
    D = np.zeros((len(p) + 1, len(t) + 1), int)
    D[:, 0], D[0] = range(len(p) + 1), range(len(t) + 1)
    for i in range(1, len(p) + 1):
        for j in range(1, len(t) + 1):
            D[i, j] = min(D[i - 1, j - 1] + (p[i - 1] != t[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j, s, d, e, a, b = len(p), len(t), 0, 0, 0, Counter(), Counter()
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (p[i - 1] != t[j - 1]):
            if p[i - 1] != t[j - 1]:
                s, a[p[i - 1]], b[t[j - 1]] = s + 1, a[p[i - 1]] + 1, b[t[j - 1]] + 1
            i, j = i - 1, j - 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            e, a[p[i - 1]], i = e + 1, a[p[i - 1]] + 1, i - 1
        else:
            d, b[t[j - 1]], j = d + 1, b[t[j - 1]] + 1, j - 1
    return s, d, e, sum((a & b).values())


for k, name in (("", "plan in use"), ("_glossplan", "planner that learned from glosses")):
    E = np.array([errors(p, t) for p, t in zip(P[k], P["_oracle"])], float)
    n = np.array([len(t) for t in P["_oracle"]], float)
    wer = E[:, :3].sum(1) / n
    print(f"{c}, {name}: WER {100 * E[:, :3].sum() / n.sum():.1f} % (replaced {100 * E[:, 0].sum() / n.sum():.1f}, missing {100 * E[:, 1].sum() / n.sum():.1f}, extra {100 * E[:, 2].sum() / n.sum():.1f}); at another place {100 * E[:, 3].sum() / n.sum():.1f}; length {sum(map(len, P[k])) / n.sum():.3f}")
    dh, db = R[k]["hand"] - R["_oracle"]["hand"], R[k]["body"] - R["_oracle"]["body"]
    for lo, hi in ((-1, 0), (0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 9)):
        m = (wer > lo) & (wer <= hi)
        if m.sum() > 9:
            print(f"   WER {max(lo, 0):.2f}-{hi:.2f}: {m.sum():4d} clips | Hand {R[k]['hand'][m].mean():.2f}, with the true plan {R['_oracle']['hand'][m].mean():.2f} ({dh[m].mean():+.2f}) | Body {db[m].mean():+.2f} | signs in the true plan {n[m].mean():.1f}")
    X = np.c_[E[:, :3] / n[:, None], np.ones(len(n))]
    r, B = np.random.default_rng(0), []
    for _ in range(1000):
        i = r.integers(0, len(n), len(n))
        B.append(np.linalg.lstsq(X[i], dh[i], rcond=None)[0])
    w, q = np.linalg.lstsq(X, dh, rcond=None)[0], np.percentile(B, [2.5, 97.5], axis=0)
    print("   Hand per 10 % of the signs: " + ", ".join(f"{z} {w[j] / 10:+.3f} [{q[0, j] / 10:+.3f}, {q[1, j] / 10:+.3f}]" for j, z in enumerate(("replaced", "missing", "extra"))))
