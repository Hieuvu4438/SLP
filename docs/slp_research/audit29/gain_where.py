"""On which clips does a candidate gain over the control: where the plan of the sentence is wrong, or everywhere? (CPU, validation, glosses for diagnosis only)
The share of the true signs that the plan has in the right order (plan_errors.py) sorts the clips into quarters.
usage: gain_where.py <corpus> <control.npz> <name=candidate.npz> ...        files {index: poses}"""
import json
import sys

import numpy as np
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points
from plan_errors import lcs

c, control, others = sys.argv[1], sys.argv[2], sys.argv[3:]
P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
O = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
o, b, h, ids = load(c, "GT")
r = np.arange(len(ids))
right = np.array([len(lcs(P[int(i)], O[int(i)])) / max(1, len(O[int(i)])) for i in ids])
size = np.diff(o)


def score(f):
    z = np.load(f)
    if "0" not in z.files:  # predictions.npz of a run is keyed by clip name
        import kit
        n = [x["name"].replace("/", "__") for x in kit.split(c).inputs]
        z = {str(i): z[k] for i, k in enumerate(n)}
    X = [z[str(int(i))] for i in ids]
    J = sum(Parallel(4)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    p = np.cumsum([0] + [len(q[0]) for q in J])
    return body_hands(pairs(np.concatenate([q[0] for q in J]).astype(np.float32), np.concatenate([q[1] for q in J]).astype(np.float32), p, b, h, o, r, r))


base = score(control)
print(f"{c}, {len(ids)} clips; control {base[:, 0].mean():.3f} {base[:, 1].mean():.3f}")
cut = lambda v: np.digitize(v, np.quantile(v, [0.25, 0.5, 0.75]))  # noqa: E731
groups = [("plan right", right, cut(right)), ("frames", size, cut(size))]
for q in others:
    n, f = q.split("=")
    d = score(f) - base
    e = 1.96 * d.std(0) / len(d) ** .5
    print(f"{n}: Body {d[:, 0].mean():+.3f}+-{e[0]:.3f} Hands {d[:, 1].mean():+.3f}+-{e[1]:.3f}")
    for g, v, k in groups:
        print("   " + "   ".join(f"{g} {v[k == j].mean():.2f} (n {int((k == j).sum())}): {d[k == j, 0].mean():+.3f} {d[k == j, 1].mean():+.3f} ({100 * d[k == j, 0].sum() / base[k == j, 0].sum():+.1f}% {100 * d[k == j, 1].sum() / base[k == j, 1].sum():+.1f}%)" for j in range(4) if (k == j).any()), flush=True)
