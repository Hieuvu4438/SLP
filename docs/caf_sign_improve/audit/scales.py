"""How much do the hands move at every time scale, against the real clip? (CPU, validation)

For a lag of k frames: root mean square of how far a part is from where it was k frames ago, over the clip, divided by the same
of the reference; median over the clips. Long lags = raising and lowering the arms, 8 to 16 frames (a third to two thirds of a
second) = the movement of a sign, 1 to 2 frames = also the noise of the pose estimation. Clips at the length each system gives them.
usage: scales.py <corpus> <clips, 0 = all> <system> ...      systems as in parts.outputs
"""

import sys

import numpy as np
from common import split
from parts import outputs, state

LAGS = (1, 2, 4, 8, 16, 32)


def moves(x):
    s = state(x)
    parts = {"wrist R": s["wrist"][:, 1], "wrist L": s["wrist"][:, 0], "palm R": s["palm"][:, 1].reshape(len(x), -1), "palm L": s["palm"][:, 0].reshape(len(x), -1), "fingers R": s["tip"][:, 1], "fingers L": s["tip"][:, 0]}
    return {n: [np.sqrt(np.square(p[k:] - p[:-k]).sum(-1).mean()) if len(p) > k else np.nan for k in LAGS] + [np.sqrt(p.var(0).sum())] for n, p in parts.items()}


if __name__ == "__main__":
    c, many, *names = sys.argv[1:]
    sp = split(c)
    outs = {n: outputs(c, n, sp) for n in names}
    there = lambda o, i: i in o if isinstance(o, dict) else i < len(o)  # noqa: E731
    ids = [i for i in range(len(sp.inputs)) if len(sp.targets[i]) > 40 and all(there(o, i) for o in outs.values())]
    if int(many):
        ids = sorted(np.random.default_rng(0).choice(ids, min(int(many), len(ids)), replace=False).tolist())
    real = {i: moves(sp.targets[i]) for i in ids}
    print(f"{c}, {len(ids)} clips: movement against the real clip by lag in frames ({', '.join(map(str, LAGS))}, whole clip)")
    for n, out in outs.items():
        got = {i: moves(np.asarray(out[i])) for i in ids}
        print(f"  {n}")
        for part in next(iter(real.values())):
            r = np.array([got[i][part] for i in ids]) / np.maximum(np.array([real[i][part] for i in ids]), 1e-6)
            print(f"    {part:10s} " + "  ".join(f"{v:.2f}" for v in np.nanmedian(r, 0)), flush=True)
