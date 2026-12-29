"""Delay between the front and the side camera of How2Sign, from the detector's points alone. No 3D pose is involved.

Both cameras see height. The delay is the shift for which the heights of wrists and elbows, relative to the shoulders, agree best.
usage: sync.py [largest delay in frames]"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clips import OUT, corpus  # noqa: E402

OBS = OUT / "observations"


def heights(k):
    """[T,4] elbows and wrists (left, right), height in shoulder-to-nose units; and their confidences"""
    p, c = k["points"].astype(float), k["conf"].astype(float)
    y = p[:, [7, 8, 9, 10], 1] - p[:, 5:7, 1].mean(1, keepdims=True)
    return y / max(np.median(np.abs(p[:, 5:7, 1].mean(1) - p[:, 0, 1])), 1e-6), c[:, [7, 8, 9, 10]]


def delay(front, side, most=60, least=2.5):
    """(best correlation, g, correlation at other peaks) with side frame = front frame + g"""
    (a, ca), (b, cb), out = heights(front), heights(side), []
    for g in range(-most, most + 1):
        t = np.arange(len(a))
        t = t[(t + g >= 0) & (t + g < len(b))]
        if len(t) < max(24, 0.5 * len(a)):
            continue
        n = d = m = 0.0
        for j in range(4):
            ok = (ca[t, j] > least) & (cb[t + g, j] > least)
            if ok.sum() < 20:
                continue
            u, v = a[t, j][ok], b[t + g, j][ok]
            u, v = u - u.mean(), v - v.mean()
            n, d, m = n + (u * v).sum(), d + (u * u).sum(), m + (v * v).sum()
        if d > 0:
            out.append((n / np.sqrt(d * m + 1e-12), g))
    if not out:
        return None
    r, g = max(out)
    far = max([q for q, h in out if abs(h - g) > 8], default=-1)
    return r, g, far


if __name__ == "__main__":
    R = []
    for c in corpus("how2sign", "val"):
        f, s = (OBS / n / "val/points" / f"{c['name']}.npz" for n in ("how2sign", "how2sign_side"))
        if f.exists() and s.exists():
            d = delay(np.load(f), np.load(s), *(int(v) for v in sys.argv[1:2]))
            if d:
                R.append((c["name"], c["signer"], *d))
    r, g, far = (np.array([x[i] for x in R]) for i in (2, 3, 4))
    print(len(R), "clips; best correlation of the heights: quartiles", np.percentile(r, [10, 25, 50, 75]).round(3), " next best peak", np.percentile(far, [25, 50, 75]).round(2))
    print("delays:", dict(zip(*[v.tolist() for v in np.unique(g, return_counts=True)])))
    by = {}
    for x in R:
        by.setdefault(x[1], []).append((x[3], round(x[2], 2)))
    for k, v in list(by.items())[:25]:
        print(k, v)
