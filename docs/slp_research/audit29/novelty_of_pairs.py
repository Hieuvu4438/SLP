"""Is a sentence harder because its signs meet for the first time? (CPU, validation) Regression of the cost per real frame of stored Residual outputs.

predictors (standardised): share of neighbouring sign pairs of the plan never seen in training, log frequency of the rarest and the mean sign, log length,
plan recall against the script (CSL only). A renderer that learned whole sentences must suffer from new pairs at equal frequency.
usage: novelty_of_pairs.py <corpus> <system> ...
"""
import json
import sys
from collections import Counter

import kit
import numpy as np
from fast import body_hands, pairs
from kin import load

c, names = sys.argv[1], sys.argv[2:]
va = kit.split(c)
P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
train = [[w for w, *_ in q] for q in P["train"].values()]
uni, bi = Counter(w for q in train for w in set(q)), Counter(z for q in train for z in set(zip(q, q[1:])))
o, b, h, ids = load(c, "GT")
X, keep = [], []
O = json.load(open("outputs/caf_improve/plans/csl_oracle.json"))["val"] if c == "csl" else None
for u, i in enumerate(ids):
    q = P["val"][int(i)]
    if len(q) < 2:
        continue
    z = list(zip(q, q[1:]))
    r = [np.mean([bi[k] == 0 for k in z]), np.mean([np.log1p(uni[w]) for w in q]), min(np.log1p(uni[w]) for w in q), np.log(o[u + 1] - o[u])]
    if O:
        r.append(sum((Counter(q) & Counter(O[int(i)])).values()) / max(1, len(O[int(i)])))
    X.append(r); keep.append(u)
X, keep = np.array(X), np.array(keep)
lab = ["new pairs", "mean freq", "rarest freq", "length"] + (["plan recall"] if O else [])
print(f"{c}: {len(keep)} clips, new pairs {100 * X[:, 0].mean():.1f} % of all; correlations with new pairs:", {l: round(float(np.corrcoef(X[:, 0], X[:, k])[0, 1]), 2) for k, l in enumerate(lab)})
Z = np.c_[np.ones(len(X)), (X - X.mean(0)) / X.std(0)]
for n in names:
    p, x, y, own = load(c, n)
    at = {int(i): k for k, i in enumerate(own)}
    s = body_hands(pairs(x, y, p, b, h, o, np.array([at[int(ids[u])] for u in keep]), keep)) / np.diff(o)[keep][:, None] * 100
    for m, part in enumerate(("Body", "Hands")):
        f = lambda I: np.linalg.lstsq(Z[I], s[I, m], rcond=None)[0]
        w = f(np.arange(len(Z)))
        rng = np.random.default_rng(0)
        boot = np.std([f(rng.integers(0, len(Z), len(Z))) for _ in range(300)], 0)
        q = X[:, 0]
        lo, hi = s[q <= np.quantile(q, 1 / 3), m].mean(), s[q >= np.quantile(q, 2 / 3), m].mean()
        print(f"   {n:18s} {part:5s} {s[:, m].mean():.2f} cm/frame; per SD: " + ", ".join(f"{l} {v:+.3f} ({v / e:+.1f} s.e.)" for l, v, e in zip(lab, w[1:], boot[1:])) + f" | few new pairs {lo:.2f}, many {hi:.2f}")
