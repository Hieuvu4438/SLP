"""How much of Body DTW is the resting posture of the clip? Its mean over time is replaced, the movement is kept.

usage: base.py <corpus>   joint space, validation, CPU; `own` must equal the stored V23 score
"""

import sys

import kit
import numpy as np
import torch
from common import load, split

from slp.evaluation.metrics import dtw_cost

c = sys.argv[1]
fk = kit.fk_model("cpu")
va, tr, z = split(c), split(c, "train"), load(f"{c}_free")
ids = np.linspace(0, len(va.inputs) - 1, min(500, len(va.inputs)), dtype=int)


@torch.no_grad()
def J(x):
    b, _ = kit.joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
    return b.numpy()


P, G = [J(z[i]) for i in ids], [J(va.targets[i]) for i in ids]
T = np.stack([J(tr.targets[i]).mean(0) for i in np.linspace(0, len(tr.inputs) - 1, 1500, dtype=int)])


def cost(p, g):
    d = np.stack([np.linalg.norm(p[:, None, j] - g[None, :, j], axis=-1) for j in range(p.shape[1])]).mean(0)
    return dtw_cost(d.astype(np.float64))[0]


own = np.stack([p.mean(0) for p in P])
rows = dict(own=own, mean_of_predictions=np.repeat(own.mean(0)[None], len(P), 0), mean_of_train=np.repeat(T.mean(0)[None], len(P), 0), median_of_train=np.repeat(np.median(T, 0)[None], len(P), 0), reference=np.stack([g.mean(0) for g in G]))
print(c, len(ids), "clips; distance of the base to the reference base (cm):", {k: round(100 * float(np.linalg.norm(v - rows["reference"], axis=-1).mean()), 2) for k, v in rows.items()})
off = 100 * np.abs(own.mean(0) - T.mean(0))
print("offset of V23's mean base from the train mean, cm per joint:", np.round(100 * np.linalg.norm(own.mean(0) - T.mean(0), axis=-1), 1))
for k, b in rows.items():
    s = np.array([cost(p - p.mean(0) + q, g) for p, q, g in zip(P, b, G)])
    print(k, round(float(s.mean()), 3), "scale of DTW:", "x100" if s.mean() < 1 else "x1", flush=True)
