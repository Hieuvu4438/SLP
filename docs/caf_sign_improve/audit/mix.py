"""Where does the network lose what the bare prototypes carry? Mix two outputs on the same time line (300 validation clips).
usage: mix.py <corpus> <network output> <bare output>"""

import sys

import kit
import numpy as np
from common import split
from scipy.spatial.transform import Rotation as R

c, A, B = sys.argv[1:4]
va = split(c)
a, b = (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (A, B))
ids = np.random.default_rng(1).permutation(len(va.inputs))[:300].tolist()
a, b = [a[str(i)] for i in ids], [b[str(i)] for i in ids]
gt, gloss = [np.asarray(va.targets[i], np.float32) for i in ids], [va.inputs[i]["gloss"].split() for i in ids]
fk, judge, total = kit.fk_model(), kit.Judge(c), sum(map(len, gloss))
PART = dict(body=(0, 30), hands=(30, 120))


def blend(x, y, w):
    """w of the way from x to y, along the shortest rotation"""
    z = x.copy()
    p, q = R.from_rotvec(x[:, :120].reshape(-1, 3)), R.from_rotvec(y[:, :120].reshape(-1, 3))
    z[:, :120] = (p * R.from_rotvec(w * (p.inv() * q).as_rotvec())).as_rotvec().reshape(-1, 120)
    z[:, 120:] = (1 - w) * x[:, 120:] + w * y[:, 120:]
    return z.astype(np.float32)


def put(x, y, part):
    z, (u, v) = x.copy(), PART[part]
    z[:, u:v] = y[:, u:v]
    return z


def show(name, p):
    d, h = kit.dtw(fk, p, gt)
    amp = np.mean([x[:, 30:120].std(0).mean() for x in p]) / np.mean([x[:, 30:120].std(0).mean() for x in gt])
    print(f"{c} {name:22s} Body {d.mean():.3f}  Hand {h.mean():.3f}  signs " + " / ".join(f"{100 * v.sum() / total:.1f}" for v in judge(fk, p, gloss).values()) + f"  finger movement {amp:.2f}", flush=True)


show("network", a)
show("bare", b)
for part in PART:
    show(f"network, bare {part}", [put(x, y, part) for x, y in zip(a, b)])
for w in (0.25, 0.5, 0.75):
    show(f"{w:.2f} of the way to bare", [blend(x, y, w) for x, y in zip(a, b)])
