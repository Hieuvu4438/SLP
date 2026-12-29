"""Where on the clip and on the body does DTW-JPE collect its error? The official path and cost, split by joint and by place in the real clip. (CPU, validation)

Every step of the official DTW path is given to the real frame it is paired with. "edge" = the first / last `E` frames of the real clip.
usage: where.py <corpus> <system> ...
"""
import sys

import numpy as np
from joblib import Parallel, delayed
from kin import load

from slp.evaluation.metrics import dtw_path

BODY = ["neck", "shoulder L", "shoulder R", "elbow L", "elbow R", "wrist L", "wrist R", "ear", "ear", "eye", "eye", "nose"]


def one(gb, rb, gh, rh):
    """official sums of the clip, and for each real frame its cost: body per joint [T, 12], hands [T, 2]"""
    d = np.sqrt(((gb[:, None] - rb[None]) ** 2).sum(-1).astype(np.float64))
    i, j = dtw_path(d.mean(-1))
    B = np.zeros((len(rb), 12))
    np.add.at(B, j, d[i, j] / 12)
    H = np.zeros((len(rb), 2))
    S = np.zeros((len(rb), 2))
    for s in (0, 1):
        q = np.sqrt(((gh[:, None, s] - rh[None, :, s]) ** 2).sum(-1).astype(np.float64)).mean(-1)
        a, b = dtw_path(q)
        np.add.at(H[:, s], b, q[a, b] / 2)
        np.add.at(S[:, s], b, 1)
    n = np.bincount(j, minlength=len(rb))
    return B, H, n, S


def table(c, name):
    o, b, h, ids = load(c, "GT")
    p, x, y, own = load(c, name)
    k = {int(i): u for u, i in enumerate(ids)}
    return list(own), Parallel(12)(delayed(one)(x[p[u]:p[u + 1]], b[o[k[int(i)]]:o[k[int(i)] + 1]], y[p[u]:p[u + 1]], h[o[k[int(i)]]:o[k[int(i)] + 1]]) for u, i in enumerate(own))


if __name__ == "__main__":
    c, names = sys.argv[1], sys.argv[2:]
    for name in names:
        _, R = table(c, name)
        B = np.mean([r[0].sum(0) for r in R], 0)
        H = np.mean([r[1].sum(0) for r in R], 0)
        steps, T = np.mean([r[2].sum() for r in R]), np.mean([len(r[0]) for r in R])
        print(f"\n{c} {name}: {len(R)} clips  Body {B.sum():.3f}  Hands {H.sum():.3f} (L {2 * H[0]:.2f} R {2 * H[1]:.2f}) | path {steps:.1f} steps for {T:.1f} real frames")
        g = dict(neck_head=[0, 7, 8, 9, 10, 11], shoulders=[1, 2], elbow_L=[3], elbow_R=[4], wrist_L=[5], wrist_R=[6])
        print("   Body by joint: " + "  ".join(f"{k} {B[v].sum():.3f}" for k, v in g.items()))
        E = [4, 8, 16, 32]
        for lab, col in (("Body", 0), ("Hands", 1)):
            out = []
            mid = np.mean([r[col][32:-32].sum() / max(1, len(r[col]) - 64) for r in R if len(r[col]) > 72])
            for side in ("first", "last"):
                lo = 0
                for e in E:
                    v = [(r[col] if side == "first" else r[col][::-1])[lo:e].sum() for r in R]
                    n = np.mean([min(len(r[col]), e) - min(len(r[col]), lo) for r in R])
                    out.append(f"{side} {lo}-{e}: {np.mean(v):.3f} (x{np.mean(v) / n / mid:.2f})")
                    lo = e
            print(f"   {lab} per frame in the middle {100 * mid:.2f} cm; " + "; ".join(out))
