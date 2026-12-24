"""How much of the power of the real movement does a system have, frequency by frequency? (CPU)

Windows of 64 frames, trunk and arms, movement around the window mean, validation split.
usage: kept.py <corpus> <system> ...        system as in parts.outputs
"""

import sys

import numpy as np
from kit import split
from parts import outputs

L, HZ = 64, np.fft.rfftfreq(64, 1 / 25)
U = [*range(30)]


def spectra(X):
    """clips of [T,D] -> windows [N, frequencies, D], complex"""
    F = [np.fft.rfft(w - w.mean(0), axis=0) for x in X for s in range(0, len(x) - L + 1, L // 2) for w in [x[s : s + L] * np.hanning(L)[:, None]]]
    return np.stack(F)


def crossing(r):
    """first frequency at which r falls below one half, linear between the bins; 0 = never above"""
    r = np.asarray(r[1:])
    if r[0] < 0.5:
        return 0.0
    k = int(np.argmax(r < 0.5)) if (r < 0.5).any() else len(r) - 1
    a, b = r[k - 1], r[k]
    return float(HZ[k] + (HZ[k + 1] - HZ[k]) * (a - 0.5) / max(a - b, 1e-9))


def main(c, *names):
    va = split(c)
    for n in names:
        A = outputs(c, n, va)
        B = [np.asarray(va.targets[i], np.float64)[:, U] for i in A]
        A = [np.asarray(A[i], np.float64)[:, U] for i in A]
        P, R = (np.mean(np.abs(spectra(X)) ** 2, 0) for X in (A, B))  # [F, D]
        share = P.sum(1) / R.sum(1)
        print(f"{n:34s} power kept at {HZ[1:9].round(2).tolist()} Hz:", share[1:9].round(2).tolist(), "| one half at", round(crossing(share), 2), "Hz", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
