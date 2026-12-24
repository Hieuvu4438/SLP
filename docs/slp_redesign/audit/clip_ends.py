"""Do the hands rest at the start and at the end of a clip, and how lively is the middle? (CPU)

A system that lifts the hands at the start and drops them at the end looks lively without signing more.
usage: clip_ends.py <corpus> <system> [...]        systems as in parts.outputs
"""

import sys

import numpy as np
import torch
from jitter import low
from kit import fk_model, joints, split
from parts import outputs

REST = -0.35  # wrist height above the neck joint in metres; lower = at rest


@torch.no_grad()
def look(fk, x):
    """share of rest at 11 places [11, 2], then amplitude, speed (wrist, 3 Hz) and hand amplitude for clip and middle 80 %"""
    b, h = joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
    w, h, n = (b[:, 5:7] - b[:, :1]).numpy(), h.numpy(), len(x)
    a, e = int(0.1 * n), max(int(0.9 * n), int(0.1 * n) + 8)
    out = []
    for part in (slice(None), slice(a, e)):
        for s in (0, 1):
            p, q = low(w[:, s : s + 1], 3)[part][:, 0], h[part, s]
            out += [np.sqrt(((p - p.mean(0)) ** 2).sum(-1).mean()), np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(), np.sqrt(((q - q.mean(0)) ** 2).sum(-1).mean())]
    return w[np.linspace(0, n - 1, 11).round().astype(int), :, 1] < REST, np.array(out)


def main(c, *names):
    torch.set_num_threads(6)
    sp, fk = split(c), fk_model()
    ref = {i: look(fk, sp.targets[i]) for i in range(len(sp.inputs))}
    for a in ("GT", *names):
        z = outputs(c, a, sp)
        r = {i: look(fk, z[i]) for i in sorted(z)} if a != "GT" else ref
        rest = 100 * np.mean([q for q, _ in r.values()], 0)
        m = np.median([q / np.maximum(ref[i][1], 1e-5) for i, (_, q) in r.items()], 0)
        for s, k in ((0, "left"), (1, "right")):
            print(f"{a:24s} {k:5s} at rest % " + " ".join(f"{v:3.0f}" for v in rest[:, s]) + "  | amplitude, speed, hand: clip " + " ".join(f"{v:.2f}" for v in m[3 * s : 3 * s + 3]) + ", middle 80 % " + " ".join(f"{v:.2f}" for v in m[6 + 3 * s : 9 + 3 * s]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
