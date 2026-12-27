"""How much of the error is the accident of one training run? The mean of the motions of several runs (rotations, frame by frame)
against every run alone, and against the first run made as small as the mean is. Diagnosis: one network is what is reported. (CPU)

usage: average.py <corpus> <output> <output> ...   (names as in parts.outputs, all with the same lengths)"""

import sys

import kit
import numpy as np
from common import split
from parts import outputs
from scipy.spatial.transform import Rotation

c, names = sys.argv[1], sys.argv[2:]
va, S = split(c), kit.Scorer(c)
Z = []
for n in names:
    z = outputs(c, n, va)
    Z.append([np.asarray(z[i], np.float32) for i in range(len(z))])


def mean(xs):
    t, xs = len(xs[0]), [kit.angles(S.fk, x) for x in xs]
    M = np.mean([Rotation.from_rotvec(x[:, :123].reshape(-1, 3)).as_matrix() for x in xs], 0)
    u, _, v = np.linalg.svd(M)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ v))[:, None]
    return kit.numbers(S.fk, np.concatenate([Rotation.from_matrix(u @ v).as_rotvec().reshape(t, -1), np.mean([x[:, 123:] for x in xs], 0)], 1))


R, L = [], []
for n, z in zip(names, Z):
    R.append(S(n, z))
    L.append(S.last)
m = [mean([z[i] for z in Z]) for i in range(len(Z[0]))]
r = S("mean of " + " + ".join(names), m)
one = {k: np.mean([l[k] for l in L], 0) for k in ("body", "hand")}
i = np.random.default_rng(0).integers(len(m), size=(4000, len(m)))
for k in one:
    d = S.last[k] - one[k]
    b = d[i].mean(1)
    print(f"   {k}: one run {one[k].mean():.3f}, the mean of {len(names)} runs {d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]", flush=True)
f = r["amp_r"] / R[0]["amp_r"]
S(f"{names[0]} x {f:.2f}", [x.mean(0) + f * (x - x.mean(0)) for x in Z[0]])
for k in one:
    print(f"   control, {k}: the first run made as small {(S.last[k] - L[0][k]).mean():+.3f}", flush=True)
