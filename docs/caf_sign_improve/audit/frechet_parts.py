"""Where does the Frechet distance to real motion come from? (CPU, validation)

The distance of lively.py (features of the frozen reader `judge`) in two parts: how far apart the means are, and how different the
spread around them is. Also after a 3 Hz low-pass on both sides (without the shaking of the pose estimate), and with one part of the
person taken from the real clip along the DTW path: what is left is made by the other parts.
usage: frechet_parts.py <corpus> <clips or 0> <system> ..."""

import sys

import numpy as np
import torch
from common import split
from jitter import low
from kit import fk_model
from lively import feats
from parts import outputs
from recog import SLICES, batched
from retrieve import readers
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist

from slp.evaluation.metrics import dtw_path


def two(a, b):
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    return float(((ma - mb) ** 2).sum()), float(np.trace(ca + cb - 2 * np.real(sqrtm(ca @ cb))))


def swapped(x, y, part):
    """features x with those of one part taken from the frames of y that DTW pairs with them"""
    to = np.zeros(len(x), int)
    i, j = dtw_path(cdist(x, y))
    to[np.asarray(i)] = np.asarray(j)
    out = x.clone()
    out[:, part] = y[torch.from_numpy(to)][:, part]
    return out


if __name__ == "__main__":
    c, many, *names = sys.argv[1:]
    sp, fk = split(c), fk_model()
    outs = {n: outputs(c, n, sp) for n in names}
    ids = [i for i in range(len(sp.inputs)) if all(i in o if isinstance(o, dict) else i < len(o) for o in outs.values())]
    if int(many):
        ids = sorted(np.random.default_rng(0).choice(ids, min(int(many), len(ids)), replace=False).tolist())
    net = readers(c)["judge"][0]
    seen = lambda xs: [v.cpu() for v in batched(fk, [np.asarray(x, np.float32) for x in xs])]  # noqa: E731
    f = lambda xs: feats(net, seen(xs))  # noqa: E731
    gt = [np.asarray(sp.targets[i], np.float32) for i in ids]
    G = seen(gt)
    g, gl = feats(net, G), f([low(x, 3) for x in gt])
    print(f"{c}, {len(ids)} clips\n{'':32s} whole = means + spread    after 3 Hz on both sides    with real places / palms / fingers", flush=True)
    for n in names:
        x = [np.asarray(outs[n][i], np.float32) for i in ids]
        X = seen(x)
        (m, s), (ml, sl) = two(feats(net, X), g), two(f([low(v, 3) for v in x]), gl)
        real = [sum(two(feats(net, [swapped(a, b, q) for a, b in zip(X, G)]), g)) for q in SLICES.values()]
        print(f"  {n:30s} {m + s:6.1f} = {m:5.1f} + {s:5.1f}      {ml + sl:6.1f} = {ml:5.1f} + {sl:5.1f}      " + " / ".join(f"{v:.1f}" for v in real), flush=True)
