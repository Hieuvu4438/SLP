"""Which frequencies of the transport cost distance, and which make the motion lively? (CPU)

Output = start + (what the transport adds, faster than <f> Hz) for trunk, arms and face; the fingers as in <fingers>, or with a
border of their own after a slash.
usage: fast_part.py <corpus> <start> <transported> <fingers> <f>[:<share of the slower rest>][/<f of the fingers>] ...      f 0 = everything
<f> = g1 : the Gaussian low-pass of the method (1 Hz) instead of a Butterworth filter; -1 : what is slower than 1 Hz instead
"""

import sys

import numpy as np
import torch
from final import Natural, movement, moving
from jitter import low
from kit import Scorer, fk_model, save, split
from parts import outputs

from methods.plan_render_refine import renderer

U = [*range(30), *range(120, 133)]
V = slice(30, 120)


def slower(d, f):
    """what is slower than `f` Hz in d [T,D]"""
    if f[0] != "g":
        return low(d, float(f)) if float(f) else 0 * d
    z = torch.from_numpy(np.asarray(d, np.float32))[None]
    return renderer.slower(z, torch.ones(1, len(d)), float(f[1:]))[0].numpy()


def main(c, start, end, fingers, *settings):
    va, S, cpu = split(c), Scorer(c), fk_model("cpu")
    gt = [np.asarray(t, np.float32) for t in va.targets]
    natural, ref = Natural(c, cpu, gt), {i: movement(cpu, x) for i, x in enumerate(gt)}
    A, B, C = (outputs(c, n, va) for n in (start, end, fingers))
    for q in settings:
        q1, _, g = q.partition("/")
        f, _, rest = q1.partition(":")
        rest, y = float(rest or 0), []
        for i in range(len(gt)):
            a, b, z = (np.asarray(v[i], np.float32) for v in (A, B, C))
            n = min(len(a), len(b), len(z))
            x, d = z[:n].copy(), (b[:n] - a[:n])[:, U]
            x[:, U] = a[:n, U] + (slower(d, f[1:]) if f[0] == "-" else d - (1 - rest) * slower(d, f))
            if g:
                x[:, V] -= slower(z[:n, V] - a[:n, V], g)
            y.append(x)
        name = f"{end} fast {q.replace('/', ',')}"
        S(name, y)
        save(f"{c}_{name}", y)
        print("      ", {k: round(float(v), 3) for k, v in (natural(range(len(y)), y) | moving(cpu, dict(enumerate(y)), ref)).items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
