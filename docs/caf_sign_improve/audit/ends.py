"""How clips begin and end: height of the wrists under the neck at the first frame, a little later and at the last frame, and how much of
the size of a clip's movement is only the raising and lowering of the arms at its two ends. (CPU)

"size" = spread of a wrist around its clip mean over that of the real clip (median over clips); "inside" = the same without the first and
the last 0.5 s. A system that looks as lively as people only by its size, and not inside, meets a target for size with its ends.
usage: ends.py <corpus> <clips or 0> <output> ...      names as in parts.outputs"""

import sys

import kit
import numpy as np
import torch
from parts import outputs

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va, fk = kit.split(c), kit.fk_model("cpu")
EDGE = {"phoenix": 12, "csl": 12, "how2sign": 12}[c]


def wrists(x):
    """[T, 2, 3] left and right wrist from the neck in cm"""
    b = kit.joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0].cpu().numpy()
    return 100 * (b[:, [5, 6]] - b[:, :1])


def spread(w):
    return np.sqrt(((w - w.mean(0)) ** 2).sum(-1).mean(0))


P = {n: outputs(c, n, va) for n in names}
ids = sorted(set.intersection(*[set(z) for z in P.values()]))
ids = [i for i in ids if len(va.targets[i]) >= 4 * EDGE and all(len(z[i]) >= 4 * EDGE for z in P.values())]
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
real = {i: wrists(va.targets[i]) for i in ids}
print(f"{c}, {len(ids)} clips of at least {4 * EDGE} frames; heights in cm under the neck, left / right wrist")
for n in ["real", *names]:
    w = real if n == "real" else {i: wrists(P[n][i]) for i in ids}
    up = lambda k: " / ".join(f"{np.mean([x[k, s, 1] for x in w.values()]):6.1f}" for s in (0, 1))  # noqa: E731
    hang = 100 * np.mean([x[0, 1, 1] < -40 for x in w.values()])
    size = np.median([spread(w[i]) / spread(real[i]) for i in ids], 0)
    inside = np.median([spread(w[i][EDGE:-EDGE]) / spread(real[i][EDGE:-EDGE]) for i in ids], 0)
    middle = " / ".join(f"{np.mean([x[EDGE:-EDGE, s, 1].mean() for x in w.values()]):6.1f}" for s in (0, 1))
    print(f"{n:32s} first {up(0)}  | after 4 frames {up(4)}  | middle {middle}  | last {up(-1)}  | right arm hangs at the start in {hang:3.0f} % | size {size[0]:.2f} / {size[1]:.2f}  inside {inside[0]:.2f} / {inside[1]:.2f}", flush=True)
