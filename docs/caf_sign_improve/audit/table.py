"""Paired comparison of scored runs: table.py <corpus> <reference> <run> ...   (names of pred/<corpus>_<name>_clips.npz)"""

import sys

import numpy as np

c, *names = sys.argv[1:]
R = {n: np.load(f"outputs/caf_improve/pred/{c}_{n}_clips.npz") for n in names}
ref, rng = R[names[0]], np.random.default_rng(0)
i = rng.integers(0, len(ref["n"]), (4000, len(ref["n"])))
print(f"{c}: difference to {names[0]} [95 % over clips]")
for n, r in R.items():
    s = f"{n:28s}"
    for k in ("body", "hand", "judge", "reader"):
        if k not in r.files:
            continue
        sign = k in ("judge", "reader")
        f = (lambda v: 100 * v.sum(-1) / r["n"].sum()) if sign else (lambda v: v.mean(-1))
        d = (r[k] - ref[k]).astype(float)
        b = 100 * d[i].sum(1) / ref["n"][i].sum(1) if sign else d[i].mean(1)
        s += f" | {k} {f(r[k]):6.{2 if sign else 3}f} ({f(d):+.3f} [{np.quantile(b, 0.025):+.3f}, {np.quantile(b, 0.975):+.3f}])"
    print(s)
