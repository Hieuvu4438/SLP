"""Why a border in Hz: the best mixture of rendering m and transported motion T if place and speed both count. (CPU)

Movement at frequency w: x = m + a(w) (T - m). The transport adds a^2 G^2 to the squared error (G = size of T - m) and leaves
(1 - a) G of the way to real motion. If that rest counts by the speed it stands for, w^2 (1 - a)^2 G^2, the best a is
(w/w0)^2 / (1 + (w/w0)^2): a high-pass filter whose border w0 is the exchange rate between place and speed, whatever G is.
If all frequencies count the same, the best a is one number (Freirich et al. 2021, Theorem 3).
usage: border.py <corpus> <rendering> <transported> <Hz> ...
"""

import sys

import numpy as np
from kept import HZ, U, spectra
from kit import split
from parts import outputs


def main(c, start, end, *borders):
    va = split(c)
    A, B = outputs(c, start, va), outputs(c, end, va)
    gap = [np.asarray(B[i], np.float64)[:n, U] - np.asarray(A[i], np.float64)[:n, U] for i in A for n in [min(len(A[i]), len(B[i]))]]
    G = np.mean(np.abs(spectra(gap)) ** 2, 0).sum(1)
    w2 = HZ**2
    share = np.cumsum(G) / G.sum()
    print("share of the way below 0.5, 1, 2 Hz:", [round(float(np.interp(h, HZ, share)), 2) for h in (0.5, 1, 2)], "| of its speed:", [round(float(np.interp(h, HZ, np.cumsum(w2 * G) / (w2 * G).sum())), 2) for h in (0.5, 1, 2)])
    place, speed = (lambda a: (a**2 * G).sum() / G.sum()), (lambda a: (w2 * (1 - a) ** 2 * G).sum() / (w2 * G).sum())
    for h in map(float, borders):
        gauss = 1 - 0.5 ** (w2 / h**2)
        cost = place(gauss)
        lo, hi = 1e-3, 1e3
        for _ in range(80):  # border of the best filter at the same cost
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if place(w2 / (w2 + mid**2)) > cost else (lo, mid)
        best = w2 / (w2 + lo**2)
        print(f"border {h:g} Hz: place error added {cost:.3f} of the whole | speed still missing: straight part of the way {speed(np.full(len(G), cost**0.5)):.3f}, Gaussian filter {speed(gauss):.3f}, best filter {speed(best):.3f} (border {lo:.2f} Hz)", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
