"""The official Body and Hands cost of many pairs in one process, by threads. Checked against slp.evaluation.metrics in `python fast.py`."""
import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=False)
def _dtw(X, Y):
    n, m, k = X.shape[0], Y.shape[0], X.shape[1]
    prev = np.full(m + 1, np.inf)
    row = np.full(m + 1, np.inf)
    prev[0] = 0.0
    for i in range(n):
        for j in range(1, m + 1):
            s = 0.0
            for q in range(k):
                a = float(X[i, q, 0]) - float(Y[j - 1, q, 0])
                b = float(X[i, q, 1]) - float(Y[j - 1, q, 1])
                c = float(X[i, q, 2]) - float(Y[j - 1, q, 2])
                s += np.sqrt(a * a + b * b + c * c)
            row[j] = s / k + min(prev[j - 1], prev[j], row[j - 1])
        prev, row = row, prev
        row[0] = np.inf
    return prev[m]


@njit(parallel=True, cache=True)
def pairs(XB, XH, xo, YB, YH, yo, I, J):
    """[pairs, 3] body, left hand, right hand of motion I[p] of X against motion J[p] of Y; frames in xo, yo offsets"""
    out = np.zeros((len(I), 3))
    for p in prange(len(I)):
        a, b, c, d = xo[I[p]], xo[I[p] + 1], yo[J[p]], yo[J[p] + 1]
        out[p, 0] = _dtw(XB[a:b], YB[c:d])
        out[p, 1] = _dtw(XH[a:b, 0], YH[c:d, 0])
        out[p, 2] = _dtw(XH[a:b, 1], YH[c:d, 1])
    return out


def body_hands(s):
    return np.c_[s[:, 0], s[:, 1:].mean(1)]


if __name__ == "__main__":
    import json

    from kin import load

    o, b, h, _ = load("phoenix", "GT")
    p, x, y, _ = load("phoenix", "caf:own_residual_s1")
    k = np.arange(len(o) - 1)
    s = body_hands(pairs(x, y, p, b, h, o, k, k)).mean(0)
    m = json.load(open("outputs/runs/own_length_residual_s1/sign_residual_refine/seed1_20261228-232940-372537/metrics.json"))
    print(s, m["soke_dtw_jpe_body"], m["soke_dtw_jpe_hand"])
