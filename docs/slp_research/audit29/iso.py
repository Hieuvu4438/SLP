"""What is left of a gain when the motion is as large as the control's? (CPU, validation, diagnosis only)
Smaller motion lowers DTW-JPE by itself. The joints of every candidate are spread around the mean posture of the clip by one factor for the corpus and joint, so
that each of the 12 body joints moves as much as in the control; the hands (points from the wrist) have one factor of their own.
Until 30/12 0:37 the factor of the body came from an eye and the nose, taken for the wrists by mistake. Older numbers are void.
usage: iso.py <corpus> <control> <candidate> ...     names of kin.py / npz of poses (consensus.py)"""
import sys

import numpy as np
from blend import get
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points

c, names = sys.argv[1], sys.argv[2:]
o, b, h, ids = load(c, "GT")
real = np.array([np.linalg.norm(b[o[v]:o[v + 1], 5:7].std(0), axis=-1) for v in range(len(ids))]).clip(1e-3)


def joints(n):
    if not n.endswith(".npz"):
        p, x, y, own = get(c, n)
        assert (np.asarray(own) == np.asarray(ids)).all()
        return p, x, y
    z = np.load(n)
    X = [z[str(int(i))] for i in ids]
    R = sum(Parallel(6)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    return np.cumsum([0] + [len(q[0]) for q in R]), np.concatenate([q[0] for q in R]), np.concatenate([q[1] for q in R])


def amplitude(p, x):
    """wrists against the real clip"""
    return np.mean([(np.linalg.norm(x[p[u]:p[u + 1], 5:7].std(0), axis=-1) / real[u]).clip(0, 4).mean() for u in range(len(ids))])


def pace(p, x):
    """metres per frame of each wrist"""
    return np.array([np.linalg.norm(np.diff(x[p[u]:p[u + 1], 5:7], axis=0), axis=-1).mean() for u in range(len(ids))])


def reach(p, x):
    """how much each of the 12 body joints moves, in metres"""
    return np.mean([np.linalg.norm(x[p[u]:p[u + 1]].std(0), axis=-1) for u in range(len(ids))], 0).clip(1e-5)


def turning(p, y):
    """how much the points of the hands move around the wrist, in metres"""
    return np.mean([np.linalg.norm(y[p[u]:p[u + 1]].reshape(p[u + 1] - p[u], -1, 3).std(0), axis=-1).mean() for u in range(len(ids))])


def spread(p, x, s):
    out = x.copy()
    for u in range(len(p) - 1):
        q = x[p[u]:p[u + 1]]
        m = q.mean(0, keepdims=True)
        out[p[u]:p[u + 1]] = m + s * (q - m)
    return out


def score(p, x, y):
    r = np.arange(len(ids))
    return body_hands(pairs(x.astype(np.float32), y.astype(np.float32), p, b, h, o, r, r))


base = None
for n in names:
    p, x, y = joints(n)
    a, f, s, q, v = amplitude(p, x), turning(p, y), score(p, x, y), reach(p, x), np.median(pace(p, x) / pace(o, b))
    if base is None:
        base, want, wish = s, q, f
    d = s - base
    t = f"  {n.split('/')[-1]:44s} amplitude {a:.3f} speed {v:.3f}  {s[:, 0].mean():.3f} {s[:, 1].mean():.3f} ({d[:, 0].mean():+.3f} {d[:, 1].mean():+.3f})"
    if n != names[0]:
        k, m = want / q, wish / f
        q = score(p, spread(p, x, k[None, :, None].astype(np.float32)), spread(p, y, m))
        e = q - base
        w = 1.96 * e.std(0) / len(e) ** .5
        t += f"   as large as the control (wrists x{k[5:7].mean():.2f}, head x{k[7:].mean():.2f}, hands x{m:.2f}): {q[:, 0].mean():.3f} {q[:, 1].mean():.3f} ({e[:, 0].mean():+.3f}+-{w[0]:.3f} {e[:, 1].mean():+.3f}+-{w[1]:.3f})"
    print(t, flush=True)
