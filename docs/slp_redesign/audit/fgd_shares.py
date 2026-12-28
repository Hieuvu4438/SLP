"""Which part of the motion carries the Fréchet distance of a system? (CPU, diagnosis)

The real clip is put on the time line of the generated one (DTW over arms and fingers). Then every one of the 16 mixtures of
slow arms (< 0.7 Hz), fast arms, wrists and fingers from the system and from the real clip is scored. Shapley values divide
the distance among the four parts; the face is not seen by the readers.
usage: fgd_shares.py <corpus> <system> ...     systems as in parts.outputs
"""

import sys
from itertools import combinations
from math import factorial

import numpy as np
from common import split
from kit import fk_model
from lively import feats, frechet
from numba import njit
from parts import outputs
from recog import batched
from retrieve import readers

PARTS = ("slow arms", "fast arms", "wrists", "fingers")
HZ = 0.7


@njit(cache=True)
def path(x, y):  # -> for every frame of x the mean index of its partners in y
    n, m = len(x), len(y)
    c = np.full((n + 1, m + 1), np.inf)
    c[0, 0] = 0
    for i in range(n):
        for j in range(m):
            c[i + 1, j + 1] = np.sqrt(((x[i] - y[j]) ** 2).sum()) + min(c[i, j], c[i, j + 1], c[i + 1, j])
    s, k, i, j = np.zeros(n), np.zeros(n), n, m
    while i > 0 and j > 0:
        s[i - 1] += j - 1
        k[i - 1] += 1
        a, b, d = c[i - 1, j - 1], c[i - 1, j], c[i, j - 1]
        if a <= b and a <= d:
            i, j = i - 1, j - 1
        elif b <= d:
            i -= 1
        else:
            j -= 1
    return s / k


def onto(y, at):
    a = np.floor(at).astype(int).clip(0, len(y) - 1)
    b, w = np.minimum(a + 1, len(y) - 1), (at - a)[:, None]
    return ((1 - w) * y[a] + w * y[b]).astype(np.float32)


def low(x, fps=25):  # zero-phase, mirrored ends
    n = len(x)
    z = np.concatenate((x[::-1], x, x[::-1]))
    f = np.fft.rfft(z, axis=0)
    h = 1 / (1 + (np.fft.rfftfreq(len(z), 1 / fps) / HZ) ** 8)
    return np.fft.irfft(f * h[:, None], len(z), axis=0)[n : 2 * n].astype(np.float32)


def main(c, *names):
    fk, sp = fk_model(), split(c)
    nets = {t: n for t, (n, _) in readers(c).items()}
    gt = {i: np.asarray(x, np.float32) for i, x in outputs(c, "GT", sp).items()}
    F = lambda xs: {t: feats(n, f) for f in [batched(fk, xs)] for t, n in nets.items()}  # noqa: E731
    G = F([gt[i] for i in sorted(gt)])
    for a in names:
        p = {i: np.asarray(x, np.float32) for i, x in outputs(c, a, sp).items()}
        two = []
        for i in sorted(p):
            x, y = p[i], gt[i]
            y = onto(y, path(x[:, 12:120].astype(np.float64), y[:, 12:120].astype(np.float64)))
            two.append((x, y, low(x[:, :24]), low(y[:, :24])))
        v = {}
        for bits in range(16):
            s = [bits >> k & 1 for k in range(4)]  # 1 = from the system
            z = []
            for x, y, lx, ly in two:
                w = y.copy()
                w[:, :24] = (lx if s[0] else ly) + (x[:, :24] - lx if s[1] else y[:, :24] - ly)
                w[:, 24:30] = (x if s[2] else y)[:, 24:30]
                w[:, 30:120] = (x if s[3] else y)[:, 30:120]
                z.append(w)
            q = F(z)
            v[bits] = {t: frechet(q[t], G[t]) for t in nets}
            print(a[:24], "from the system:", [n for n, k in zip(PARTS, s) if k], {t: round(r, 1) for t, r in v[bits].items()}, flush=True)
        for t in nets:
            share = []
            for k in range(4):
                rest, total = [j for j in range(4) if j != k], 0
                for r in range(4):
                    for q in combinations(rest, r):
                        b = sum(1 << j for j in q)
                        total += factorial(r) * factorial(3 - r) / 24 * (v[b | 1 << k][t] - v[b][t])
                share.append(total)
            print(f"SHARE {a[:24]:24s} {t:6s} stretched real {v[0][t]:.1f} system {v[15][t]:.1f} | " + ", ".join(f"{n} {x:.1f} ({x / (v[15][t] - v[0][t]):.0%})" for n, x in zip(PARTS, share)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
