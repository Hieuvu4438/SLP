"""Which body part holds the signs back? Give the output the real part, or the real motion the part of the output. (CPU, oracle, diagnosis only)

The real motion is brought to the time line of the output along the DTW path (body and hands), so timing plays no part. Parts are
exchanged as joint rotations: a real wrist on the arm of the output is not quite the real palm in space.
usage: swap.py <corpus> <output, as in parts.outputs> [clips]      also saves the mixtures as pred/<corpus>_swap_<name>.npz
"""

import sys

import kit
import numpy as np
import torch
from parts import PART, outputs

from slp.evaluation.metrics import dtw_path

c, name, n = sys.argv[1], sys.argv[2], int((sys.argv[3:] + ["300"])[0])
torch.set_num_threads(8)
va, fk = kit.split(c), kit.fk_model("cpu")
P = outputs(c, name, va)
ids = np.random.default_rng(1).permutation(sorted(P))[:n].tolist()
gt, out = [np.asarray(va.targets[i], np.float32) for i in ids], [np.asarray(P[i], np.float32) for i in ids]
gloss = [va.inputs[i]["gloss"].split() for i in ids]
judge, total = kit.Judge(c), sum(map(len, gloss))


def warp(g, x):
    a, b = (kit.joints(fk, torch.from_numpy(q)) for q in (x, g))
    cost = 0.5 * torch.cdist(a[0].flatten(1), b[0].flatten(1)) / 12**0.5 + 0.5 * torch.cdist(a[1].flatten(1), b[1].flatten(1)) / 42**0.5
    i, j = dtw_path(cost.numpy().astype(np.float64))
    return g[[int(np.median(j[i == k])) for k in range(len(x))]]


def put(x, y, parts):
    z = x.copy()
    for p in parts:
        for q in PART[p]:
            z[:, 3 * q : 3 * q + 3] = y[:, 3 * q : 3 * q + 3]
    return z


real = [warp(g, x) for g, x in zip(gt, out)]
SETS = dict(fingers=["fingers_R", "fingers_L"], wrists=["wrist_R", "wrist_L"], arms=["collar", "shoulder_R", "elbow_R", "shoulder_L", "elbow_L"])
SETS |= dict(hands=SETS["fingers"] + SETS["wrists"], right=[p for p in PART if p.endswith("_R")], left=[p for p in PART if p.endswith("_L")])


def show(label, key, p):
    b, h = kit.dtw(fk, p, gt)
    np.savez_compressed(f"outputs/caf_improve/pred/{c}_swap_{key}.npz", **{str(i): x for i, x in zip(ids, p)})
    print(f"{c} {label:34s} signs " + " / ".join(f"{100 * v.sum() / total:.1f}" for v in judge(fk, p, gloss).values()) + f"  Body {b.mean():.3f}  Hand {h.mean():.3f}", flush=True)


show("output", "output", out)
show("real, on the output's time line", "real", real)
for k, s in SETS.items():
    show(f"output + real {k}", f"plus_{k}", [put(x, y, s) for x, y in zip(out, real)])
for k in ("fingers", "wrists", "arms", "left", "right"):
    show(f"real with the output's {k}", f"minus_{k}", [put(y, x, SETS[k]) for x, y in zip(out, real)])
