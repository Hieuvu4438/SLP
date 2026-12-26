"""Is the Body error a wrong resting posture or wrong movement? (CPU, validation, diagnosis)   usage: posture.py <corpus> <output> ...

The mean over time of the joints of a part is replaced, the movement around it stays (rotation vectors, small angles assumed).
"""

import sys

import kit
import numpy as np
import torch
from parts import PART, outputs

c, names = sys.argv[1], sys.argv[2:]
torch.set_num_threads(8)
va, tr, fk = kit.split(c), kit.split(c, "train"), kit.fk_model("cpu")
pick = np.random.default_rng(0).permutation(len(tr.targets))[:3000]
base = np.mean([np.asarray(tr.targets[i], np.float32)[:, :120].mean(0) for i in pick], 0)
P = {n: outputs(c, n, va) for n in names}
ids = np.random.default_rng(1).permutation(sorted(set.intersection(*(set(p) for p in P.values()))))[:300].tolist()
gt = [np.asarray(va.targets[i], np.float32) for i in ids]
SETS = dict(trunk=["neck_head", "collar"], shoulders=["shoulder_R", "shoulder_L"], elbows=["elbow_R", "elbow_L"])
SETS["trunk, shoulders, elbows"] = SETS["trunk"] + SETS["shoulders"] + SETS["elbows"]


def move(x, to, parts):
    z = x.copy()
    for p in parts:
        for q in PART[p]:
            u = slice(3 * q, 3 * q + 3)
            z[:, u] += to[u] - x[:, u].mean(0)
    return z


ref = {}


def show(name, label, p):
    b, h = kit.dtw(fk, p, gt)
    ref.setdefault(name, (b, h))
    d, e = b - ref[name][0], h - ref[name][1]
    ci = lambda v: 1.96 * v.std() / len(v) ** 0.5
    print(f"{c} {name:24s} {label:44s} Body {b.mean():.3f} ({d.mean():+.3f} ± {ci(d):.3f})  Hand {h.mean():.3f} ({e.mean():+.3f} ± {ci(e):.3f})", flush=True)


for n in names:
    x = [np.asarray(P[n][i], np.float32) for i in ids]
    show(n, "as it is", x)
    for k, s in SETS.items():
        show(n, f"train mean: {k}", [move(q, base, s) for q in x])
    for k, s in SETS.items():
        show(n, f"clip mean (oracle): {k}", [move(q, g[:, :120].mean(0), s) for q, g in zip(x, gt)])
still = [np.repeat(np.concatenate((base, np.zeros(13, np.float32)))[None], len(P[names[0]][i]), 0).astype(np.float32) for i in ids]
show("still", "train mean pose, does not move", still)
