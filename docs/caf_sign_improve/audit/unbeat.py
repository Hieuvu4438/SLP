"""Does the benchmark reward the artificial beat of 16 frames? Score a system as it is, without the movement at that period (and at
half of it), and, as a control for taking movement away, without that at a period next to it. (CPU, validation; see rhythm.py)

usage: unbeat.py <corpus> <output> ...    (names as in outputs/caf_improve/pred, or V23)
"""

import sys

import kit
import numpy as np
from common import split
from parts import outputs


def without(x, periods, width=0.007):
    """x [T,133] minus its movement at these periods"""
    x = np.asarray(x, np.float64)
    n = len(x)
    line = x[0] + (x[-1] - x[0]) * np.linspace(0, 1, n)[:, None]
    f = np.fft.rfft(np.concatenate([x - line, (x - line)[::-1]]), axis=0)  # mirrored, so that the ends stay
    at = np.fft.rfftfreq(2 * n)
    f[np.any([np.abs(at - 1 / p) < width for p in periods], 0)] = 0
    return (np.fft.irfft(f, n=2 * n, axis=0)[:n] + line).astype(np.float32)


if __name__ == "__main__":
    c, *names = sys.argv[1:]
    sp, S = split(c), kit.Scorer(c)
    for n in names:
        o = outputs(c, n if n == "V23" else f"caf:{n}", sp)
        p = [np.asarray(o[i]) for i in range(len(sp.inputs))]
        for label, q in (("as it is", p), ("without 16 and 8", [without(x, (16, 8)) for x in p]), ("without 22 and 11", [without(x, (22, 11)) for x in p])):
            r = S(f"tmp {n} {label}", q)
            print(f"{c} {n:24s} {label:20s} body {r['body']:.3f} hand {r['hand']:.3f} amplitude {r['amp_l']:.2f} {r['amp_r']:.2f} speed {r['spd_r']:.2f}", flush=True)
