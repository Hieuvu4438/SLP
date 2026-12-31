"""How far do two readings of a sentence disagree, and does that tell what their agreement brings? (CPU, validation, no reference is used)

For squared errors the mean of two estimates is better than the two are on average by exactly a quarter of their squared distance (Krogh and Vedelsby 1995).
So the distance between two readings in the slow part (below 1 Hz, where they agree) bounds the gain, and it can be measured without any score.
Outputs must have the same clip lengths. Printed: root mean square distance per joint in cm, slower and faster than 1 Hz; arms (elbows, wrists), trunk, hands around the wrist.
usage: ambiguity.py <first.npz> <other.npz> [...]"""
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from kin import points
from scipy.ndimage import gaussian_filter1d

SIGMA = np.sqrt(np.log(2)) / (2 * np.pi * 1.0) * 25  # frames; halves the power at 1 Hz, as methods/accord_flow/accord.py


def slow(x):
    return gaussian_filter1d(x.reshape(len(x), -1), SIGMA, axis=0, mode="nearest").reshape(x.shape)


def bodies(z, ids):
    J = sum(Parallel(6)(delayed(points)([z[i] for i in ids[k:k + 40]]) for k in range(0, len(ids), 40)), [])
    return [(q[0].astype(np.float32), q[1].astype(np.float32).reshape(len(q[1]), -1, 3)) for q in J]


a = np.load(sys.argv[1])
ids = sorted(a.files, key=int)
A = bodies(a, ids)
unit = 100 if np.abs(A[0][0]).max() < 5 else 1  # metres -> cm
print(f"{Path(sys.argv[1]).stem}, {len(ids)} clips; cm")
for f in sys.argv[2:]:
    B = bodies(np.load(f), ids)
    out = {}
    for part, pick in (("arms", lambda q: q[0][:, 3:7]), ("shoulders and head", lambda q: q[0][:, [1, 2, 7, 8, 9, 10, 11]]), ("hands", lambda q: q[1])):
        d = [pick(p)[: min(len(p[0]), len(q[0]))] - pick(q)[: min(len(p[0]), len(q[0]))] for p, q in zip(A, B)]
        s = [slow(x) for x in d]
        rms = lambda v: unit * float(np.mean([(x ** 2).sum(-1).mean() for x in v])) ** 0.5  # noqa: E731
        out[part] = (rms(s), rms([x - y for x, y in zip(d, s)]))
    print(f"  {Path(f).stem:36s} " + "   ".join(f"{k} slow {v[0]:.2f} fast {v[1]:.2f}" for k, v in out.items()), flush=True)
