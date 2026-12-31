"""Which signs? One network signs many plans of a sentence; the motions are laid on one time line and their rotations averaged. (CPU, CSL validation)
Is what the sentence leaves open about the choice of signs better averaged over than guessed? Same length for all, so nothing is won by length.
usage: plan_mean.py [draws]   after plan_risk_make.py; writes /dev/shm/review29/poses_csl_plans<K>_mean.npz"""
import json
import sys

import kit
import numpy as np
from consensus import one, whole  # noqa: F401
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points

K = int(sys.argv[1]) if len(sys.argv) > 1 else 6
va = kit.split("csl")
z = np.load("/dev/shm/review29/plan_risk.npz")
off, x = z["off"], z["x"]
rows = json.load(open("/dev/shm/review29/plan_risk.json"))
of = {}
for k, (t, _, n) in enumerate(rows):
    of.setdefault(t, []).append((k, n))


def make(q):
    """in use | the likeliest draws, mean with all weights equal | without the plan in use"""
    first, rest = q[0][0], sorted(q[1:], key=lambda a: -a[1])[:K]
    ks = [first] + [k for k, _ in rest]
    P = [x[off[k]:off[k + 1]] for k in ks]
    J = points(P)
    a = one(P, J)[0] if len(P) > 1 else P[0]
    w = P[:1] + [P[0]] * len(rest) + P[1:]  # half of the weight stays with the plan in use
    b = one(w, J[:1] + [J[0]] * len(rest) + J[1:])[0] if len(P) > 1 else P[0]
    return P[0], b, a, points([P[0], b, a])


texts = list(of)
out = dict(zip(texts, Parallel(14)(delayed(make)(of[t]) for t in texts)))
o, b, h, ids = load("csl", "GT")
real = [np.linalg.norm(b[o[v]:o[v + 1], 5:7].std(0), axis=-1) for v in range(len(ids))]
pace = [np.linalg.norm(np.diff(b[o[v]:o[v + 1], 5:7], axis=0), axis=-1).mean() for v in range(len(ids))]
base = None
for v, tag in enumerate(("plan in use", f"half in use, half {K} others", f"mean of all {K + 1}")):
    J = [out[va.inputs[int(i)]["text"]][3][v] for i in ids]
    p = np.cumsum([0] + [len(q[0]) for q in J])
    s = body_hands(pairs(np.concatenate([q[0] for q in J]), np.concatenate([q[1] for q in J]), p, b, h, o, np.arange(len(ids)), np.arange(len(ids))))
    base = s if base is None else base
    d = s - base
    e = 1.96 * d.std(0) / len(d) ** .5
    amp = np.mean([np.clip(np.linalg.norm(q[0][:, 5:7].std(0), axis=-1) / np.maximum(r, 1e-3), 0, 4).mean() for q, r in zip(J, real)])
    fast = np.median([np.linalg.norm(np.diff(q[0][:, 5:7], axis=0), axis=-1).mean() / r for q, r in zip(J, pace)])
    print(f"  {tag:28s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}  ({d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f})  amplitude {amp:.2f}  wrist speed {fast:.2f}", flush=True)
    np.savez(f"/dev/shm/review29/poses_csl_plans{K}_{v}.npz", **{str(int(i)): out[va.inputs[int(i)]["text"]][v] for i in ids})
