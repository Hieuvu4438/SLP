"""Which joints does a gain come from? The official alignment (the mean over the joints), its cost split by joint; the hands split into direction and shape.
Hands are measured from the wrist, so their cost knows nothing of where the wrist is: direction = what one rotation of the whole hand per frame pair takes away.
(CPU, validation, stored motions)   usage: by_joint.py <corpus> <npz> <npz> ...     differences are to the first"""
import sys

import kit
import numpy as np
from kin import load, points
from numba import njit

J = ["neck", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri", "l_ear", "r_ear", "l_eye", "r_eye", "nose"]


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


def turned(x, y):
    """x after the rotation about the wrist that brings it closest to y; [T, 21, 3]"""
    u, _, vt = np.linalg.svd(np.einsum("tki,tkj->tij", x, y))
    d = np.sign(np.linalg.det(np.einsum("tij,tjk->tik", u, vt)))
    u[..., -1] *= d[:, None]
    return np.einsum("tki,tij,tjk->tkk" if False else "tki,tij->tkj", x, np.einsum("tij,tjk->tik", u, vt))


c = sys.argv[1]
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
name = {x["name"].replace("/", "__"): u for u, x in enumerate(kit.split(c).inputs)}
num = lambda k: int(k) if k.isdigit() else name[k.replace("/", "__")]  # noqa: E731
first = None
for f in sys.argv[2:]:
    z = np.load(f)
    k = sorted(z.files, key=num)
    R = []
    for i in k:
        (B, H), = points([z[i]])
        v = at[num(i)]
        y, g = b[o[v] : o[v + 1]].astype(np.float64), h[o[v] : o[v + 1]].astype(np.float64)
        p = np.array(path(B.astype(np.float64), y))
        s = np.linalg.norm(B[p[:, 0]] - y[p[:, 1]], axis=-1).sum(0)
        hand = []
        for u in (0, 1):
            q = np.array(path(H[:, u].astype(np.float64), g[:, u]))
            a, d = H[q[:, 0], u].astype(np.float64), g[q[:, 1], u]
            hand += [np.linalg.norm(a - d, axis=-1).mean(-1).sum(), np.linalg.norm(turned(a, d) - d, axis=-1).mean(-1).sum()]
        R.append([*s, *hand])
    R = np.array(R)
    first = R if first is None else first
    d, e = (R - first).mean(0), 1.96 * (R - first).std(0) / len(R) ** 0.5
    body = R[:, :12].mean(1)
    print(f"\n{f[-70:]}   Body {body.mean():.3f}")
    for n, i in (("trunk+head", [0, 1, 2, 7, 8, 9, 10, 11]), ("elbows", [3, 4]), ("wrists", [5, 6])):
        q = R[:, i].sum(1) / 12
        g = q - first[:, i].sum(1) / 12
        print(f"  {n:10s} share of Body {q.mean():.3f}  gain {g.mean():+.3f}+-{1.96 * g.std() / len(g) ** 0.5:.3f}")
    print("  each joint " + "  ".join(f"{n} {R[:, i].mean():.2f}({d[i]:+.2f})" for i, n in enumerate(J)))
    print("  left hand %.3f, shape only %.3f | right hand %.3f, shape only %.3f | gain left %+.3f shape %+.3f, right %+.3f shape %+.3f" % (*R[:, 12:].mean(0), *d[12:]))
