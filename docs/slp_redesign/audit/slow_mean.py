"""Is the slow part of a rendering closer to the reference when it is the mean of several models? (CPU, validation)

The other outputs are put on the time line of the first (cheapest warping path, smoothed); trunk, arms and face slower than 1 Hz are
averaged, everything else is that of the first.
usage: slow_mean.py <corpus> <first> <other>[+<other>...]:<share of the others>[:<Hz>[:<part>]] ...
part = trunk | left | right | same (only where both outputs agree whether an arm hangs or signs)
"""

import sys

import numpy as np
import torch
from fast_part import U, slower
from final import Natural, movement, moving
from kit import Scorer, fk_model, joints, save, split
from parts import outputs

from methods.plan_render_refine.refiner import ARM
from methods.plan_render_refine.warping import distances, monotone_map, paths, sample_at


def on_line(fk, x, y):
    """y on the time line of x"""
    x, y = (torch.as_tensor(np.asarray(v, np.float32)) for v in (x, y))
    n = len(x)
    y = torch.nn.functional.interpolate(y.T[None], size=n, mode="linear", align_corners=True)[0].T
    (a, h), (b, g) = joints(fk, x), joints(fk, y)
    c = distances(a[None], b[None]).mean(0) + 0.5 * sum(distances(h[None, :, s], g[None, :, s]).mean(0) for s in (0, 1))
    f = monotone_map(*paths(c, [n], [n]), torch.ones(1, n, dtype=torch.bool))
    return sample_at(y[None], f)[0].numpy()


def hangs(fk, x):
    """[T,2] the wrist (left, right) is lower than the elbow by more than 10 cm"""
    b = joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0].numpy()
    return b[:, 5:7, 1] < b[:, 3:5, 1] - 0.10


def main(c, first, *mixes):
    torch.set_num_threads(6)
    va, S, fk = split(c), Scorer(c), fk_model("cpu")
    gt = [np.asarray(t, np.float32) for t in va.targets]
    natural, ref = Natural(c, fk, gt), {i: movement(fk, x) for i, x in enumerate(gt)}
    base, near = outputs(c, first, va), {}
    for mix in mixes:
        names, share, *hz = mix.split(":")
        part, hz = hz[1] if len(hz) > 1 else "", hz[:1]
        out = []
        for i in range(len(gt)):
            x = np.asarray(base[i], np.float32)
            d = np.zeros_like(x)
            for name in names.split("+"):
                if name not in near:
                    z = outputs(c, name, va)
                    near[name] = {k: on_line(fk, base[k], z[k]) for k in range(len(gt))}
                d += (near[name][i] - x) / len(names.split("+"))
            y = x.copy()
            q = float(share) * slower(d, hz[0] if hz else "g1")
            if part in ("left", "right"):
                q[:, [k for k in range(133) if k not in ARM[part == "right"]]] = 0
            if part == "trunk":
                q[:, [*ARM[0], *ARM[1]]] = 0
            if part == "same":
                other = np.mean([hangs(fk, near[k][i]) for k in names.split("+")], 0) > 0.5
                same = np.stack([np.convolve(np.pad((hangs(fk, x) == other)[:, a].astype(np.float32), 6, mode="edge"), np.ones(13) / 13, "valid") for a in (0, 1)], 1)
                for a in (0, 1):
                    q[:, ARM[a]] *= same[:, a, None]
            y[:, U] += q[:, U]
            out.append(y)
        tag = f"{first} + slow {mix}".replace("/", "_")
        S(tag, out)
        save(f"{c}_{tag}", out)
        print("      ", {a: round(float(b), 3) for a, b in (natural(range(len(out)), out) | moving(fk, dict(enumerate(out)), ref)).items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
