"""What does the noise at the beginning of the transport cost? Linear theory, one frequency and channel at a time, on validation. (CPU)
P0 = power of the rendering, P1 = power of real motion, N = power of white noise with s times the spread of the residual.
The flow multiplies the beginning by (P1 / (P0 + N)) ** .5, so it carries rendering and noise alike.
usage: gauss_noise.py <corpus> <rendering> <s> ..."""

import sys
import numpy as np
import torch
from kit import ROOT, split
from parts import outputs

c, start, *S = sys.argv[1:]
va = split(c)
L = 64
A = outputs(c, start, va)
sig = torch.load(ROOT / "ckpt" / f"{c}_transport[parts=arms,pairs=held].pt", map_location="cpu", weights_only=False)["sigma"].cpu().numpy()
PART = {"trunk + arms": [*range(30)], "face": [*range(120, 133)], "fingers": [*range(30, 120)]}


def power(Z, U):
    F = []
    for i in A:
        x, n = np.asarray(Z[i], np.float64)[:, U] / sig[U], min(len(A[i]), len(va.targets[i]))
        for s in range(0, n - L + 1, L // 2):
            w = x[s : s + L]
            f = np.abs(np.fft.rfft(w - w.mean(0), axis=0) / L) ** 2
            f[1:-1] *= 2
            F.append(f)
    return np.mean(F, 0)  # [33, D]


w = np.fft.rfftfreq(L, 1 / 25)
for part, U in PART.items():
    P0, P1 = power(A, U), power(dict(enumerate(va.targets)), U)
    white = np.full(33, 2 / L)
    white[0], white[-1] = 0, 1 / L
    print(
        f"\n{part}: power rendering {P0.sum(0).mean():.3f}, real {P1.sum(0).mean():.3f}; per band <1, 1-3, >3 Hz:",
        *(f"{P0[(w >= a) & (w < b)].sum(0).mean():.4f}/{P1[(w >= a) & (w < b)].sum(0).mean():.4f}" for a, b in ((0, 1), (1, 3), (3, 13))),
    )
    for s in map(float, S):
        N = s**2 * white[:, None]
        g = np.sqrt(P1 / (P0 + N + 1e-12))
        random, own = g**2 * N, g * P0
        mse = P1 + P1 - 2 * own  # to the real motion, if the rendering is its mean
        r = [f"{(random[k].sum(0) / np.maximum(P1[k].sum(0), 1e-12)).mean():.2f}" for k in ((w > 0) & (w < 1), (w >= 1) & (w < 3), w >= 3)]
        print(
            f"  s {s:4.2f}: random part of the movement {random.sum(0).mean():.3f} (share <1, 1-3, >3 Hz: {', '.join(r)}); expected square to the real motion {mse.sum(0).mean():.3f}; largest factor {np.percentile(g[1:], 99):.1f}",
            flush=True,
        )
