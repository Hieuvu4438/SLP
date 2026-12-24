"""What does the clock of an output cost, apart from its poses? The same motion on another clock. (CPU, validation)

true     the clock of the reference: where the cheapest warping path leads, smoothed; the length stays that of the output
other    the clock that belongs to another clip of about the same length, stretched: a real clock that knows nothing of this sentence
half     half of the way to the true clock (offsets halved): what a predictor would bring that finds half of it
even<g>  own rhythm sharpened (g > 0) or evened out (g < 0): the time spent at a frame is multiplied by its speed ** -g
usage: clock.py <corpus> <system> <clock> ...
"""

import sys

import numpy as np
import torch
from final import Natural, movement, moving
from kit import Scorer, fk_model, joints, split
from parts import outputs

from methods.plan_render_refine.warping import distances, paths, sample_at


def clocks(fk, y, gt):
    """per clip: position in the output, 0..1, at even steps of the reference's time [101]"""
    out = []
    for a, b in zip(y, gt):
        a, b = (torch.as_tensor(np.asarray(v, np.float32)) for v in (a, b))
        n, m = len(a), len(b)
        size = max(n, m)
        (ba, ha), (bb, hb) = joints(fk, a), joints(fk, b)
        c = distances(bb[None], ba[None]).mean(0) + 0.5 * sum(distances(hb[None, :, s], ha[None, :, s]).mean(0) for s in (0, 1))
        full = torch.full((1, size, size), 1e6)
        full[0, :m, :n] = c[0]
        i, j, w = paths(full, [m], [n])  # reference frame -> output frame
        mask = torch.arange(size)[None] < m
        fr = torch.arange(size)[None].float() * (n - 1) / max(m - 1, 1)
        s = torch.zeros(1, size).scatter_add_(1, i, j.float() * w) / torch.zeros(1, size).scatter_add_(1, i, w).clamp_min(1)
        d = torch.nn.functional.avg_pool1d(torch.nn.functional.pad((torch.where(mask, s, fr) - fr)[:, None, :m], (4, 4), mode="replicate"), 9, 1)[0, 0]
        f = torch.cummax(fr[0, :m] + d, 0).values.clamp(0, n - 1).numpy() / max(n - 1, 1)
        f = (f - f[0]) / max(f[-1] - f[0], 1e-6)
        out.append(np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, m), f))
    return out


def retimed(x, f):
    x = np.asarray(x, np.float32)
    n = len(x)
    at = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(f)), f) * (n - 1)
    return sample_at(torch.from_numpy(x)[None], torch.from_numpy(at.astype(np.float32))[None])[0].numpy()


def even(fk, x, g):
    from jitter import low

    w = low(joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0][:, 5:7].numpy(), 6)
    v = np.linalg.norm(np.diff(w, axis=0), axis=-1).sum(-1)
    v = np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, "valid")
    t = np.r_[0, np.cumsum(np.maximum(v, 0.2 * np.median(v)) ** -g)]
    return np.interp(np.linspace(0, 1, 101), t / t[-1], np.linspace(0, 1, len(t)))


def main(c, name, *kinds):
    torch.set_num_threads(6)
    va, S, fk = split(c), Scorer(c), fk_model("cpu")
    gt = [np.asarray(t, np.float32) for t in va.targets]
    natural, ref = Natural(c, fk, gt), {i: movement(fk, x) for i, x in enumerate(gt)}
    z = outputs(c, name.partition("::")[0], va)
    y = [z[i] for i in range(len(gt))]
    true = clocks(fk, y, gt)
    line = np.linspace(0, 1, 101)
    off = [np.abs(f - line).mean() * len(x) for f, x in zip(true, y)]
    print(f"{name}: the true clock is off an even one by {np.mean(off):.2f} frames on average, {np.percentile(off, 90):.2f} in one clip of ten", flush=True)
    order = np.argsort([len(x) for x in y])
    other = np.empty(len(y), int)
    other[order] = order[(np.arange(len(y)) + 1) % len(y)]
    for k in kinds:
        f = {"true": lambda i: true[i], "other": lambda i: true[other[i]], "half": lambda i: (true[i] + line) / 2, "as": lambda i: line}.get(k) or (lambda i, g=float(k[4:]): even(fk, y[i], g))
        q = [retimed(x, f(i)) for i, x in enumerate(y)]
        S(f"{name.rpartition('::')[2]} clock {k}", q)
        print("      ", {a: round(float(b), 3) for a, b in (natural(range(len(q)), q) | moving(fk, dict(enumerate(q)), ref)).items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
