"""Do two kinds of networks make different mistakes? (CPU, validation, diagnosis only)

Every motion of B is laid on the time line of A (alignment of the two OUTPUTS, no real clip), then joints are averaged half and half.
Two seeds of one network are the control: what they gain is luck of training; what two kinds gain beyond that is a systematic error of each kind.
Also the exchange of parts: Body of B with Hands of A (both on the time line of A).
usage: blend.py <corpus> <A> <B> ...      a name of kin.py, or a run folder
"""
import sys
from pathlib import Path

import numpy as np
from fast import body_hands, pairs
from kin import HERE, load
from numba import njit, prange


@njit(cache=True)
def lay(X, Y):
    """for every frame of X the mean of the frames of Y on the cheapest path"""
    n, m, k = X.shape[0], Y.shape[0], X.shape[1]
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(n):
        for j in range(m):
            s = 0.0
            for q in range(k):
                d = 0.0
                for r in range(3):
                    d += (float(X[i, q, r]) - float(Y[j, q, r])) ** 2
                s += np.sqrt(d)
            D[i + 1, j + 1] = s / k + min(D[i, j], D[i, j + 1], D[i + 1, j])
    lo, hi = np.zeros(n, np.int64), np.zeros(n, np.int64)
    i, j = n, m
    hi[n - 1] = m - 1
    while True:
        lo[i - 1] = j - 1
        if i == 1 and j == 1:
            break
        a, b, c = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
        if a <= b and a <= c:
            i, j = i - 1, j - 1
            hi[i - 1] = j - 1
        elif b <= c:
            i = i - 1
            hi[i - 1] = j - 1
        else:
            j = j - 1
    return lo, hi


@njit(parallel=True, cache=True)
def onto(XB, XH, xo, YB, YH, yo, K):
    """B on the frames of A; one path for the whole pose, hands placed at the wrists"""
    B, H = np.zeros_like(XB), np.zeros_like(XH)
    for u in prange(len(xo) - 1):
        v = K[u]
        a, b, c, d = xo[u], xo[u + 1], yo[v], yo[v + 1]
        P = np.concatenate((XB[a:b], XH[a:b, 0], XH[a:b, 1]), 1)
        Q = np.concatenate((YB[c:d], YH[c:d, 0], YH[c:d, 1]), 1)
        lo, hi = lay(P, Q)
        for t in range(b - a):
            w = hi[t] - lo[t] + 1
            for s in range(lo[t], hi[t] + 1):
                B[a + t] += YB[c + s] / w
                H[a + t] += YH[c + s] / w
    return B, H


def get(c, n):
    if not n.startswith("outputs/"):
        return load(c, n)
    stored = n.endswith(".npz")  # outputs of together.py: {clip index: poses}
    f = HERE / (Path(n).name if stored else f"{c}_run_{n.strip('/').split('/')[-3]}.npz")
    if not f.exists():
        import kit
        from joblib import Parallel, delayed
        from kin import points
        va = kit.split(c)
        z = np.load(n if stored else Path(n) / "predictions.npz")
        X = [z[str(q) if stored else r["name"].replace("/", "__")] for q, r in enumerate(va.inputs)]
        R = sum(Parallel(12)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
        np.savez(f, ids=np.arange(len(X)), off=np.cumsum([0] + [len(b) for b, _ in R]), body=np.concatenate([b for b, _ in R]), hand=np.concatenate([h for _, h in R]))
    z = np.load(f)
    return z["off"], z["body"], z["hand"], z["ids"]


if __name__ == "__main__":
    c, A, others = sys.argv[1], sys.argv[2], sys.argv[3:]
    o, b, h, ids = load(c, "GT")
    p, x, y, own = get(c, A)
    at = {int(i): u for u, i in enumerate(ids)}
    k, r = np.array([at[int(i)] for i in own]), np.arange(len(own))
    T = np.diff(o)[k]
    real = np.array([np.linalg.norm(b[o[v]:o[v + 1], -2:].std(0), axis=-1) for v in k])

    def show(tag, B, H, off, base=None):
        s = body_hands(pairs(B, H, off, b, h, o, r, k))
        amp = np.array([np.linalg.norm(B[off[u]:off[u + 1], -2:].std(0), axis=-1) for u in r])
        fast = np.array([np.linalg.norm(np.diff(B[off[u]:off[u + 1], -2:], axis=0), axis=-1).mean() for u in r]) / np.array([np.linalg.norm(np.diff(b[o[v]:o[v + 1], -2:], axis=0), axis=-1).mean() for v in k])
        t = f"  {tag:52s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}"
        if base is not None:
            d = s - base
            e = 1.96 * d.std(0) / len(d) ** .5
            t += f"  ({d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f})"
        print(t + f"  length {np.diff(off).sum() / T.sum():.3f}  amplitude {(amp / real.clip(1e-3)).clip(0, 4).mean():.2f}  wrist speed {np.median(fast):.2f}", flush=True)
        return s
    from scipy.ndimage import gaussian_filter1d

    def slow(D, off, hz=1.0, fps=25.0):
        """what changes slower than hz, clip by clip"""
        return np.concatenate([gaussian_filter1d(D[off[u]:off[u + 1]], 0.8326 / (2 * np.pi * hz) * fps, axis=0, mode="nearest") for u in range(len(off) - 1)])
    print(c)
    sumB, sumH, m = x.astype(np.float64), y.astype(np.float64), 1
    base = show("A = " + A.split("/")[-3] if "/" in A else A, x, y, p)
    # controls: what do a smaller and a smoother A cost by themselves?
    mid = np.concatenate([np.repeat(x[p[u]:p[u + 1]].mean(0, keepdims=True), p[u + 1] - p[u], 0) for u in r])
    midh = np.concatenate([np.repeat(y[p[u]:p[u + 1]].mean(0, keepdims=True), p[u + 1] - p[u], 0) for u in r])
    show("   A, 5 % smaller around its mean posture", (mid + 0.95 * (x - mid)).astype(np.float32), (midh + 0.95 * (y - midh)).astype(np.float32), p, base)
    show("   A, 10 % smaller", (mid + 0.9 * (x - mid)).astype(np.float32), (midh + 0.9 * (y - midh)).astype(np.float32), p, base)
    for hz in (3.0, 1.5):
        show(f"   A without what is faster than {hz} Hz", slow(x, p, hz).astype(np.float32), slow(y, p, hz).astype(np.float32), p, base)
    for n in others:
        q, u, v, jds = get(c, n)
        K = np.array([{int(i): w for w, i in enumerate(jds)}[int(i)] for i in own])
        tag = Path(n).stem if n.endswith(".npz") else n.split("/")[-3] if "/" in n else n
        s = body_hands(pairs(u, v, q, b, h, o, K, k))
        print(f"  {tag:52s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}  length {np.diff(q)[K].sum() / T.sum():.3f}")
        B, H = onto(x, y, p, u, v, q, K)
        show("   on the time line of A", B, H, p, base)
        show("   half A, half B", (x + B) / 2, (y + H) / 2, p, base)
        sumB, sumH, m = sumB + B, sumH + H, m + 1
        if m > 2:
            show(f"   mean of A and the first {m - 1}", (sumB / m).astype(np.float32), (sumH / m).astype(np.float32), p, base)
            show(f"   ... only what is slower than 1 Hz, the rest of A", (x + slow(sumB / m - x, p)).astype(np.float32), (y + slow(sumH / m - y, p)).astype(np.float32), p, base)
