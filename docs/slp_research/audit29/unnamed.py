"""Is the gain of co-learning where the plan leaves out signs that the sentence does not write? (CPU, CSL-Daily validation; glosses for diagnosis only)
Per clip: shares of the true signs that the plan misses, written and not written in the sentence, and the share of planned signs that are wrong.
usage: unnamed.py        reads trust_room_csl.npy of trust_room.py (Residual, plan, words, Residual seed 1)"""
import json

import kit
import numpy as np
from kin import load
from plan_errors import lcs

L = lambda f: (lambda d: d["val"] if isinstance(d, dict) else d)(json.load(open(f"outputs/caf_improve/plans/{f}.json")))  # noqa: E731
O, A = L("csl_oracle"), L("csl")
va = kit.split("csl").inputs
o, *_, ids = load("csl", "GT")
T = np.load("outputs/slp_research/review29/trust_room_csl.npy")
X = []
for i in map(int, ids):
    q, p, t = O[i], A[i], va[i]["text"]
    hit, back = lcs(p, q), lcs(q, p)
    m = max(1, len(q))
    X.append([sum(j not in hit and g in t for j, g in enumerate(q)) / m, sum(j not in hit and g not in t for j, g in enumerate(q)) / m, 1 - len(back) / max(1, len(p)), np.log(np.diff(o)[len(X)])])
X = np.array(X)
print("mean shares: missed and written %.3f, missed and not written %.3f, planned but wrong %.3f" % tuple(X[:, :3].mean(0)))
Z = np.c_[np.ones(len(X)), (X - X.mean(0)) / X.std(0)]
rng = np.random.default_rng(0)
for name, k in (("plan reading - Residual", 1), ("words - Residual", 2), ("Residual seed 1 - Residual", 3)):
    for part, j in (("Body", 0), ("Hands", 1)):
        d = T[:, k, j] - T[:, 0, j]
        fit = lambda s: np.linalg.lstsq(Z[s], d[s], rcond=None)[0]  # noqa: E731, B023
        w, B = fit(np.arange(len(d))), np.array([fit(rng.integers(0, len(d), len(d))) for _ in range(1000)])
        print(f"{name:27s} {part:5s} mean {w[0]:+.3f} | per standard deviation: " + "  ".join(f"{n} {w[u]:+.3f} [{np.quantile(B[:, u], .025):+.3f}; {np.quantile(B[:, u], .975):+.3f}]" for u, n in enumerate(("missed written", "missed unwritten", "wrong", "length"), 1)))
