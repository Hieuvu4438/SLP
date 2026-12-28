"""Which way of spoiling REAL clips moves the reader's features in the same direction as a system does? (CPU, diagnosis)

D = covariance of the features (lively.feats) minus that of the real clips. cos(D of a spoiled copy, D of the system) says
whether the two errors look alike, whatever their size. Every spoiled copy has one mechanism.
usage: fgd_like.py <corpus> <system> ...     systems as in parts.outputs
"""

import sys

import numpy as np
from common import split
from kit import fk_model
from lively import feats, frechet
from parts import outputs
from recog import batched
from retrieve import readers
from scipy.cluster.vq import kmeans2, vq
from scipy.ndimage import gaussian_filter1d, shift

ARMS, WRISTS, L, R = slice(12, 30), slice(24, 30), slice(30, 75), slice(75, 120)
LEFT = np.r_[12:15, 18:21, 24:27, 30:75]
rng = np.random.default_rng(0)


def smooth(x, part, s):  # s: frames
    y = x.copy()
    y[:, part] = gaussian_filter1d(x[:, part], s, axis=0, mode="nearest")
    return y


def shrink(x, part, a):
    y = x.copy()
    m = x[:, part].mean(0)
    y[:, part] = m + a * (x[:, part] - m)
    return y


def late(x, part, k):
    y = x.copy()
    y[:, part] = shift(x[:, part], (k, 0), order=1, mode="nearest")
    return y


def drift(x, size, s):
    y = x.copy()
    e = gaussian_filter1d(rng.standard_normal((len(x) + 200, 18)), s, axis=0)[100:-100]
    y[:, ARMS] += size * e * np.sqrt(2 * np.sqrt(np.pi) * s)
    return y


def even(x):  # the same path at a constant speed
    v = np.linalg.norm(np.diff(x[:, 12:120], axis=0), axis=1) + 1e-4
    t = np.r_[0, np.cumsum(gaussian_filter1d(v, 2))]
    at = np.interp(np.linspace(0, t[-1], len(x)), t, np.arange(len(x)))
    return resample(x, at)


def resample(x, at):
    a = np.floor(at).astype(int).clip(0, len(x) - 1)
    b, w = np.minimum(a + 1, len(x) - 1), (at - a)[:, None]
    return ((1 - w) * x[a] + w * x[b]).astype(np.float32)


def aligned(x, y):  # y on the clock of x
    d = ((x[:, None, 12:120] - y[None, :, 12:120]) ** 2).sum(-1)
    c = np.full((len(x) + 1, len(y) + 1), np.inf)
    c[0, 0] = 0
    for i in range(len(x)):
        for j in range(len(y)):
            c[i + 1, j + 1] = d[i, j] + min(c[i, j], c[i, j + 1], c[i + 1, j])
    i, j, at = len(x), len(y), [[] for _ in x]
    while i and j:
        at[i - 1].append(j - 1)
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda q: c[q])
    return resample(y, np.array([np.mean(a) for a in at]))


def main(c, *names):
    fk, sp = fk_model(), split(c)
    nets = {t: n for t, (n, _) in readers(c).items()}
    gt = {i: np.asarray(x, np.float32) for i, x in outputs(c, "GT", sp).items()}

    def F(p):
        f = batched(fk, [np.asarray(p[i], np.float32) for i in sorted(p)])
        return {t: feats(n, f).astype(np.float64) for t, n in nets.items()}

    G = F(gt)
    book = {k: kmeans2(np.concatenate([x[::4, k] for x in gt.values()]), 64, minit="++", seed=0)[0] for k in (L, R)}

    def decided(x, w=0.7):
        y = x.copy()
        for k in (L, R):
            y[:, k] = w * book[k][vq(x[:, k], book[k])[0]] + (1 - w) * x[:, k]
        return y

    twin = outputs(c, "other signer", sp)
    pairs = {i: aligned(gt[i], np.asarray(y, np.float32)) for i, y in twin.items() if 0.5 < len(y) / len(gt[i]) < 2}

    def swap(x, y, part):
        z = x.copy()
        z[:, part] = y[:, part]
        return z

    both = np.r_[30:120]
    ways = {
        "fingers blurred in time (6)": lambda x: smooth(x, both, 6),
        "arms blurred in time (4)": lambda x: smooth(x, ARMS, 4),
        "palms blurred in time (8)": lambda x: smooth(x, WRISTS, 8),
        "fingers, amplitude .7": lambda x: shrink(x, both, 0.7),
        "arms, amplitude .8": lambda x: shrink(x, ARMS, 0.8),
        "fingers held to 64 shapes (.7)": decided,
        "fingers 5 frames late": lambda x: late(x, both, 5),
        "left hand 5 frames late": lambda x: late(x, LEFT, 5),
        "arms drift slowly": lambda x: drift(x, 0.25, 12),
        "arms shake": lambda x: drift(x, 0.08, 1),
        "even speed": even,
    }
    rows = {k: ({i: f(x) for i, x in gt.items()}, G) for k, f in ways.items()}
    own = F({i: gt[i] for i in pairs})  # the paired rows are compared with the real clips that have a twin
    rows["mean of two signers"] = {i: (gt[i] + y) / 2 for i, y in pairs.items()}, own
    rows["fingers of the other signer"] = {i: swap(gt[i], y, both) for i, y in pairs.items()}, own
    D = lambda a, b: np.cov(a.T) - np.cov(b.T)  # noqa: E731
    cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731
    P = {a: F(outputs(c, a, sp)) for a in names}
    S = {a: {t: D(P[a][t], G[t]) for t in nets} for a in names}
    for a in names:
        for b in names:
            if a < b:
                print("systems", a[:24], b[:24], {t: round(cos(S[a][t], S[b][t]), 2) for t in nets}, flush=True)
    for k, (z, ref) in rows.items():
        q = F(z)
        print(f"{k:32s} n {len(z):4d} " + " | ".join(f"{t} fgd {frechet(q[t], ref[t]):5.1f} cos " + " ".join(f"{cos(D(q[t], ref[t]), S[a][t]):+.2f}" for a in names) for t in nets), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
