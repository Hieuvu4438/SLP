"""How much of the hand score comes from short visits to the constant pose that the references hold for a lost hand? (CPU)

Every stretch of at most k frames in which a hand holds that pose is replaced by interpolating between its neighbours.
usage: flicker.py <corpus> <system> [...]        systems as in parts.outputs
"""

import sys

import numpy as np
from hand_by_missing import hands
from joblib import Parallel, delayed
from kit import split
from parts import outputs


def runs(m):
    """[(first, end), ...] of the stretches where m holds"""
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def fill(x, flat, k):
    x = np.array(x, np.float32)
    for s in (0, 1):
        u = slice(30 + 45 * s, 75 + 45 * s)
        for a, b in runs(np.abs(x[:, u] - flat[u]).max(1) < 0.05):
            if b - a <= k and (a > 0 or b < len(x)):
                left, right = x[a - 1, u] if a else x[b, u], x[b, u] if b < len(x) else x[a - 1, u]
                w = np.arange(1, b - a + 1)[:, None] / (b - a + 1)
                x[a:b, u] = (1 - w) * left + w * right
    return x


def main(c, *names):
    from slp.evaluation.smplx_fk import soke_stats

    mean, std = soke_stats()
    flat, sp = -mean / std, split(c)

    def lost(x, s):
        return np.abs(np.asarray(x)[:, 30 + 45 * s : 75 + 45 * s] - flat[30 + 45 * s : 75 + 45 * s]).max(1) < 0.05

    for a in ["GT", *names]:
        z = outputs(c, a, sp)
        R = [[runs(lost(z[i], s)) for i in sorted(z)] for s in (0, 1)]
        n = sum(len(z[i]) for i in z)
        print(f"{a:28s} " + "  ".join(f"{k}: {100 * sum(b - a for r in R[s] for a, b in r) / n:4.1f} % of frames, {np.mean([len(r) for r in R[s]]):.1f} stretches per clip, {100 * np.mean([b - a <= 3 for r in R[s] for a, b in r] or [0]):.0f} % of them up to 3 frames" for s, k in ((0, "left"), (1, "right"))), flush=True)
        if a == "GT":
            continue
        for k in (0, 3, 6, 12):
            r = np.array(Parallel(8)(delayed(hands)(fill(z[i], flat, k), sp.targets[i]) for i in sorted(z))).mean(0)
            print(f"    stretches up to {k:2d} frames filled: left {r[0]:.3f} right {r[1]:.3f} hand {r.mean():.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
