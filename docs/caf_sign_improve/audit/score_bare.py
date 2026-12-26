"""Quick scores of stored validation motions (CPU is enough); names as in parts.outputs.   usage: score_bare.py <corpus> <output> ..."""

import sys

import kit
import numpy as np
from common import split
from parts import outputs

c, names = sys.argv[1], sys.argv[2:]
va, S, first = split(c), kit.Scorer(c), None
for n in names:
    z = outputs(c, n, va)
    S(n, [z[i] for i in range(len(z))])
    first = first or S.last
    r = []
    for k, v in S.last.items():
        d, m = np.asarray(v, float) - np.asarray(first[k], float), k in ("body", "hand")
        i = np.random.default_rng(0).integers(len(d), size=(2000, len(d)))
        s = d[i].mean(1) if m else 100 * d[i].sum(1) / S.n[i].sum(1)
        r.append(f"{k} {d.mean() if m else 100 * d.sum() / S.n.sum():+.3f} [{np.percentile(s, 2.5):+.3f}, {np.percentile(s, 97.5):+.3f}]")
    print("   against the first:", "; ".join(r), flush=True)
