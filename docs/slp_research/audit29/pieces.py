"""What is one piece of true information worth for Hands? Residual's stored validation motions, each hand (from the wrist, as the metric has it) corrected with
one true piece, scored by the official DTW.  An upper bound with the real clip in hand, never a system.  (CPU)

Frames are paired by the official alignment of the untouched output. A rotation about the wrist that brings the output closest to the real hand is taken
over the whole clip (posture), over a window of about a second (slow), or for each frame (direction); shape = the real hand turned the way the output is.
astray = the posture correction of another clip, the control.          usage: pieces.py <corpus> <stored system>
"""
import sys

import numpy as np
from by_path import path
from joblib import Parallel, delayed
from kin import load
from scipy.ndimage import gaussian_filter1d

FPS = {"phoenix": 25, "csl": 30, "how2sign": 24}


def turn(A):
    """rotation Q, row vectors x Q ~ y, from the sums of x' y; [..., 3, 3]"""
    u, _, vt = np.linalg.svd(A)
    u = u.copy()
    u[..., -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def cost(x, y):
    p = path(x, y)
    return sum(np.linalg.norm(x[i] - y[j], axis=-1).mean() for i, j in p)


def size(x):
    return np.sqrt(((x - x.mean(0)) ** 2).sum(-1).mean())


def one(x, y, other, fps):
    """x, y [T, 21, 3]"""
    x, y = x.astype(np.float64), y.astype(np.float64)
    P = np.array(path(x, y))
    A, Y, n = np.zeros((len(x), 3, 3)), np.zeros_like(x), np.zeros(len(x))
    np.add.at(A, P[:, 0], np.einsum("tki,tkj->tij", x[P[:, 0]], y[P[:, 1]]))
    np.add.at(Y, P[:, 0], y[P[:, 1]])
    np.add.at(n, P[:, 0], 1)
    Y /= n[:, None, None]
    whole = turn(A.sum(0))
    each = turn(A)
    V = {"own": x, "posture": x @ whole, "slow": x @ turn(gaussian_filter1d(A, 0.25 * fps, axis=0, mode="nearest")), "direction": x @ each,
         "shape": Y @ np.swapaxes(each, 1, 2), "astray": x @ other}
    return [(cost(v, y), size(v) / max(size(y), 1e-6)) for v in V.values()], list(V)


def whole(x, y):
    P = np.array(path(x.astype(np.float64), y.astype(np.float64)))
    return turn(np.einsum("tki,tkj->ij", x[P[:, 0]].astype(np.float64), y[P[:, 1]].astype(np.float64)))


if __name__ == "__main__":
    c, name = sys.argv[1], sys.argv[2]
    o, _, h, ids = load(c, "GT")
    xo, _, xh, xi = load(c, name)
    at = {int(i): u for u, i in enumerate(ids)}
    take = np.random.default_rng(0).permutation(len(xi))[:500]
    X = [xh[xo[k]:xo[k + 1]] for k in take]
    Y = [h[o[at[int(xi[k])]]:o[at[int(xi[k])] + 1]] for k in take]
    run = Parallel(8)
    R = run(delayed(whole)(x[:, s], y[:, s]) for x, y in zip(X, Y) for s in range(2))
    G = run(delayed(one)(x[:, s], y[:, s], R[(2 * k + 2 + s) % len(R)], FPS[c]) for k, (x, y) in enumerate(zip(X, Y)) for s in range(2))
    names = G[0][1]
    S = np.array([g[0] for g in G]).reshape(len(X), 2, len(names), 2)
    H = S[..., 0].mean(1)
    print(f"{c} {name}: {len(X)} clips drawn at random")
    for q, n in enumerate(names):
        d = H[:, q] - H[:, 0]
        print(f"   {n:10s} Hands {H[:, q].mean():.3f}  ({d.mean():+.3f}+-{1.96 * d.std() / len(d) ** .5:.3f})   left {S[:, 0, q, 0].mean():.3f} right {S[:, 1, q, 0].mean():.3f}   amplitude {S[:, :, q, 1].mean():.2f}")
