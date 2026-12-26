"""Paired differences between stored scores of validation clips.   usage: paired.py <corpus> <first> <other> ...   (names as in outputs/caf_improve/pred)"""

import sys

import numpy as np

c, first, *rest = sys.argv[1:]
load = lambda n: dict(np.load(f"outputs/caf_improve/pred/{c}_{n}_clips.npz"))
A = load(first)
n = A["n"]
i = np.random.default_rng(0).integers(len(n), size=(4000, len(n)))
total = lambda q, k: q[k].mean() if k in ("body", "hand") else 100 * q[k].sum() / n.sum()
print(f"{first:32s}" + "  ".join(f"{k} {total(A, k):.3f}" for k in A if k != "n"))
for r in rest:
    B, o = load(r), []
    for k in A:
        if k != "n":
            d = B[k].astype(float) - A[k].astype(float)
            s = d[i].mean(1) if k in ("body", "hand") else 100 * d[i].sum(1) / n[i].sum(1)
            o.append(f"{k} {total(B, k):.3f} ({total(B, k) - total(A, k):+.3f} [{np.percentile(s, 2.5):+.3f}, {np.percentile(s, 97.5):+.3f}])")
    print(f"{r:32s}" + "  ".join(o))
