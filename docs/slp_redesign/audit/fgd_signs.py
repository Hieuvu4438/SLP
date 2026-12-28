"""Is the Fréchet distance about WHICH signs are shown, or about HOW each one is shown? (CPU, diagnosis)

The features are those of lively.py: one vector per 4 frames, before the output layer of a sign reader. Every vector gets
the class that the reader itself sees in it (blank included). Rows, all against the vectors of the real clips:
  whole      the system as it is
  which      real vectors, re-weighted to the class frequencies of the system: signs chosen, nothing else
  how        vectors of the system, re-weighted to the real class frequencies
  how-mean   the same, and every class mean moved to the real one: what is left is the variation inside a sign
Classes with fewer than `few` vectors on either side are pooled into one.
usage: fgd_signs.py <corpus> <system> ...     systems as in parts.outputs
"""

import sys

import numpy as np
import torch
from common import split
from kit import fk_model
from lively import feats
from parts import outputs
from recog import batched
from retrieve import readers
from scipy.linalg import sqrtm


def moments(x, w=None):
    w = np.full(len(x), 1 / len(x)) if w is None else w / w.sum()
    m = w @ x
    return m, (x - m).T @ ((x - m) * w[:, None])


def distance(a, b):
    (ma, ca), (mb, cb) = a, b
    return float(((ma - mb) ** 2).sum() + np.trace(ca + cb - 2 * np.real(sqrtm(ca @ cb))))


def parts_of(x, kx, g, kg, few=20):
    """x, g: vectors [N,D] of the system and of the real clips; kx, kg: their classes"""
    n = max(kx.max(), kg.max()) + 1
    cx, cg = np.bincount(kx, minlength=n), np.bincount(kg, minlength=n)
    rare = (cx < few) | (cg < few)
    kx, kg = np.where(rare[kx], n, kx), np.where(rare[kg], n, kg)
    fx, fg = np.bincount(kx, minlength=n + 1) / len(kx), np.bincount(kg, minlength=n + 1) / len(kg)
    real = moments(g)
    to_real = (fg / np.maximum(fx, 1e-12))[kx]
    y = x.copy()
    for k in np.unique(kx):
        if (kg == k).any():
            y[kx == k] += g[kg == k].mean(0) - x[kx == k].mean(0)
    return dict(
        whole=distance(moments(x), real),
        which=distance(moments(g, (fx / np.maximum(fg, 1e-12))[kg]), real),
        how=distance(moments(x, to_real), real),
        how_mean=distance(moments(y, to_real), real),
        blank=float(fx[0]), blank_real=float(fg[0]), classes=int((~rare).sum()), pooled=float(fg[n]),
        change=float(np.abs(fx - fg).sum() / 2),
    )


def main(c, *names):
    fk, sp = fk_model(), split(c)
    nets = {t: n for t, (n, _) in readers(c).items()}
    gt = outputs(c, "GT", sp)

    def get(p):
        f = batched(fk, [np.asarray(p[i], np.float32) for i in sorted(p)])
        out = {}
        for t, n in nets.items():
            v = feats(n, f)
            with torch.no_grad():
                k = np.concatenate([n.out(torch.as_tensor(v[s : s + 65536]).to(n.out.weight.device)).argmax(-1).cpu().numpy() for s in range(0, len(v), 65536)])
            out[t] = v.astype(np.float64), k
        return out

    real = get(gt)
    for a in names:
        z = get(outputs(c, a, sp))
        for t in nets:
            r = parts_of(*z[t], *real[t])
            print(f"{a[:40]:40s} {t:6s} " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
