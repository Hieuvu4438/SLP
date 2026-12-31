"""The official alignment, as in by_joint.py, importable without running that script."""
import numpy as np
from numba import njit


@njit(cache=True)
def path(X, Y):
    """frame pairs of the best alignment, as metrics.py aligns (mean over joints of the distance)"""
    n, m = len(X), len(Y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(n):
        for j in range(m):
            s = 0.0
            for q in range(X.shape[1]):
                s += np.sqrt(((X[i, q] - Y[j, q]) ** 2).sum())
            D[i + 1, j + 1] = s / X.shape[1] + min(D[i, j], D[i, j + 1], D[i + 1, j])
    i, j, out = n, m, []
    while i > 0 and j > 0:
        out.append((i - 1, j - 1))
        a, b, c = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
        if a <= b and a <= c:
            i, j = i - 1, j - 1
        elif b <= c:
            i -= 1
        else:
            j -= 1
    return out
