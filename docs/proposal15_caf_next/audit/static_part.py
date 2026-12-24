"""How much of the Body DTW error is a per-clip constant posture and how much is movement?

usage: static_part.py <corpus> [n]   CPU only. Joint space, SOKE Body joints, pelvis aligned.
Oracle swaps: the constant part (clip mean) or the moving part is taken from the reference.
"""
import sys

import numpy as np
import torch
from common import load, split
from scipy.spatial.distance import cdist

from slp.evaluation.metrics import dtw_cost, dtw_path
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

NAME = ["spine1", "spine2", "spine3", "neck", "lcollar", "rcollar", "head", "lshoulder", "rshoulder", "lelbow", "relbow", "lwrist", "rwrist"]
c, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300
torch.set_num_threads(4)
va, tr, z, fk = split(c), split(c, "train"), load(f"{c}_free"), default_fk()
ub = list(UPPER_BODY_IDX)


def body(x):
    j = np.asarray(fk(np.asarray(x, np.float32))[0], np.float32)
    return (j - j[:, :1])[:, ub]


def cost(p, g):
    return sum(cdist(p[:, k], g[:, k]) for k in range(p.shape[1])) / p.shape[1]


rng = np.random.default_rng(0)
ids = np.sort(rng.choice(len(va.inputs), min(n, len(va.inputs)), False))
T = [body(tr.targets[i]) for i in rng.choice(len(tr.inputs), 600, False)]
mu = np.mean([t.mean(0) for t in T], 0)
res, per, off = {}, [], []
for i in ids:
    p, g = body(z[i]), body(va.targets[i])
    pm, gm = p.mean(0), g.mean(0)
    for k, x in {
        "V23": p,
        "V23, constant part = GT": p - pm + gm,
        "V23, constant part = train mean": p - pm + mu,
        "GT movement, constant part = V23": g - gm + pm,
        "GT movement, constant part = train mean": g - gm + mu,
        "no movement, constant part = V23": np.repeat(pm[None], len(p), 0),
        "no movement, constant part = GT": np.repeat(gm[None], len(p), 0),
        "no movement, constant part = train mean": np.repeat(mu[None], len(p), 0),
    }.items():
        res.setdefault(k, []).append(dtw_cost(cost(x, g))[0])
    a, b = dtw_path(cost(p, g))
    per.append(np.linalg.norm(p[a] - g[b], axis=-1).sum(0) / len(ub))
    off.append((np.linalg.norm(pm - gm, axis=-1), np.linalg.norm(mu - gm, axis=-1), pm - gm))
print(c, "n", len(ids))
for k, v in res.items():
    print(f"  {k:42s} {np.mean(v):8.3f}")
_, cl = np.unique([va.inputs[i]["text"] for i in ids], return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, cl.max() + 1, cl.max() + 1), minlength=cl.max() + 1)[cl] for _ in range(2000)]).astype(float)
for k, v in res.items():
    if k != "V23":
        d = np.array(v) - np.array(res["V23"])
        b = (W @ d) / W.sum(1)
        print(f"  minus V23: {k:42s} {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]")
names = {j: s for j, s in zip([3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], NAME)}
print("  joint       share of Body   |clip mean - GT|: V23, train mean")
for k, j in enumerate(ub):
    print(f"  {names.get(j, j)!s:10s} {np.mean(per, 0)[k]:8.3f}   {np.mean([o[0] for o in off], 0)[k]:8.4f} {np.mean([o[1] for o in off], 0)[k]:8.4f}")
