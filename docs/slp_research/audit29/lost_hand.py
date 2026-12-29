"""How much of DTW-JPE Hands is collected on frames where the reference has no hand? (CPU, validation)

A hand that the fitter lost is stored as the same constant hand pose for many frames (exactly equal finger numbers in consecutive frames).
usage: lost_hand.py <corpus> <system> ...
"""
import sys

import kit
import numpy as np
from joblib import Parallel, delayed
from kin import load

from slp.evaluation.metrics import dtw_path


def one(g, r, lost):
    q = np.sqrt(((g[:, None].astype(np.float64) - r[None]) ** 2).sum(-1)).mean(-1)
    a, b = dtw_path(q)
    v = np.bincount(b, q[a, b], minlength=len(r))
    n = np.bincount(b, minlength=len(r))
    return v[lost].sum(), v[~lost].sum(), n[lost].sum(), n[~lost].sum()


if __name__ == "__main__":
    c, names = sys.argv[1], sys.argv[2:]
    va = kit.split(c)
    F = [np.asarray(t)[:, 30:120].reshape(-1, 2, 45) for t in va.targets]
    allf = np.concatenate(F)
    M = []
    for s in (0, 1):
        x = np.round(allf[:, s], 4)
        u, n = np.unique(x, axis=0, return_counts=True)
        M.append(u[n.argmax()])
        print(f"{c} {'LR'[s]}: the most common hand pose is {100 * n.max() / len(x):.1f} % of the frames, the next {np.sort(n)[-2] / len(x) * 100:.2f} %")
    L = [np.stack([(np.round(f[:, s], 4) == M[s]).all(-1) for s in (0, 1)], 1) for f in F]
    o, _, h, ids = load(c, "GT")
    for name in names:
        p, _, y, own = load(c, name)
        k = {int(i): u for u, i in enumerate(ids)}
        for s in (0, 1):
            R = np.array(Parallel(12)(delayed(one)(y[p[u]:p[u + 1], s], h[o[k[int(i)]]:o[k[int(i)] + 1], s], L[int(i)][:, s]) for u, i in enumerate(own)), float)
            t = R.sum(0)
            full = np.mean([L[int(i)][:, s].mean() for i in own])
            print(f"   {name:22s} {'LR'[s]}: Hands {(R[:, 0] + R[:, 1]).mean():.2f}; frames without a hand {100 * full:.1f} %, they hold {100 * t[0] / (t[0] + t[1]):.1f} % of the error; per step {100 * t[0] / max(t[2], 1):.2f} cm there, {100 * t[1] / t[3]:.2f} cm elsewhere", flush=True)
