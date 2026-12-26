"""How much of DTW-JPE is only the length of the clips? The same motion, played faster or slower, scored again. (CPU, validation)

DTW-JPE adds up the distances along the path, so a shorter output meets fewer pairs of frames. Every motion of <output> is brought
to <factor> x its length by linear interpolation, or ("as:<system>") clip by clip to the length of another system's output.
usage: pace.py <corpus> <clips or 0 = all> <output> <factor | as:system> ...     -> also outputs/caf_improve/pace.jsonl
"""

import json
import sys

import kit
import numpy as np
from common import split
from parts import outputs

c, many, name, asks = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
va = split(c)
z = outputs(c, name, va)
others = {a: outputs(c, a[3:], va) for a in asks if a.startswith("as:")}
ids = [i for i in range(len(va.inputs)) if i in z and all(i in q for q in others.values())]
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
S, first = kit.Scorer(c, sub=ids), None


def played(x, n):
    x = np.asarray(x, np.float32)
    t = np.linspace(0, len(x) - 1, max(2, n))
    a = np.minimum(t.astype(int), len(x) - 2)
    w = (t - a)[:, None].astype(np.float32)
    return x[a] * (1 - w) + x[a + 1] * w


def report(tag, p):
    global first
    r = S(f"{name} {tag}", p)
    first = first or S.last
    d = {}
    for k in ("body", "hand"):
        v = np.asarray(S.last[k], float) - np.asarray(first[k], float)
        b = v[np.random.default_rng(0).integers(len(v), size=(2000, len(v)))].mean(1)
        d[k] = [round(float(q), 3) for q in (v.mean(), *np.percentile(b, [2.5, 97.5]))]
    print("   against the first row:", d, flush=True)
    with open("outputs/caf_improve/pace.jsonl", "a") as f:
        f.write(json.dumps(dict(corpus=c, output=name, ask=tag, clips=len(ids), against_first=d, **{k: v for k, v in r.items() if k not in ("corpus", "name")})) + "\n")
    return S.last


for a in asks:
    if a.startswith("as:"):
        o = others[a]
        theirs = report(f"[{a[3:]} itself]", [o[i] for i in ids])
        ours = report(a, [played(z[i], len(o[i])) for i in ids])
        for k in ("body", "hand"):
            v = np.asarray(ours[k], float) - np.asarray(theirs[k], float)
            b = v[np.random.default_rng(0).integers(len(v), size=(2000, len(v)))].mean(1)
            print(f"   same length, {name} minus {a[3:]}: {k} {v.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]", flush=True)
    else:
        report(f"x {a}", [np.asarray(z[i], np.float32) if float(a) == 1 else played(z[i], round(float(a) * len(z[i]))) for i in ids])
