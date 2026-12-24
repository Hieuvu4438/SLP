"""Hands that meet: keep the slow part of the transport too where the transported hands come close. (CPU, validation, stored outputs)

Both settings of a run share rendering, time line and draw, so a frame-wise mix of them is a choice of the border: 1 Hz where the hands are
apart, 0 Hz where they are close. Weight 1 below <near> cm between the wrists of the 0 Hz output, 0 above <far> cm, smoothed over 9 frames.
usage: contact.py <corpus> <output, border 1 Hz> <output, border 0 Hz> <near>:<far> ...
"""

import sys

import numpy as np
import torch
from final import Natural, movement, moving
from kit import Scorer, fk_model, joints, save, split
from parts import outputs

from methods.plan_render_refine.refiner import ARM

ARMS = [k for a in ARM for k in a if k < 30]  # shoulders to wrists; the fingers are the same in both outputs


def wrists(fk, x):
    return joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0].numpy()[:, 5:7]


def held(d):
    """least distance that is kept for 3 frames, as in parts.py"""
    return min(max(d[i : i + 3]) for i in range(max(1, len(d) - 2)))


def main(c, split_name, full_name, *rules):
    torch.set_num_threads(6)
    va, S, fk = split(c), Scorer(c), fk_model("cpu")
    gt = [np.asarray(t, np.float32) for t in va.targets]
    natural, ref = Natural(c, fk, gt), {i: movement(fk, x) for i, x in enumerate(gt)}
    a, b = (outputs(c, n, va) for n in (split_name, full_name))
    W = [wrists(fk, x) for x in gt]
    real = np.array([held(np.linalg.norm(w[:, 0] - w[:, 1], axis=-1)) < 0.15 for w in W])

    def report(name, out):
        near = np.array([held(np.linalg.norm(w[:, 0] - w[:, 1], axis=-1)) < 0.15 for w in (wrists(fk, x) for x in out)])
        S(name, out)
        q = natural(range(len(out)), out) | moving(fk, dict(enumerate(out)), ref)
        hit = (near & real).sum()
        print("      ", {k: round(float(v), 3) for k, v in q.items()}, f"hands meet: {near.sum()} clips (real {real.sum()}), found {100 * hit / real.sum():.1f} %, right {100 * hit / max(1, near.sum()):.1f} %", flush=True)

    report(split_name, [np.asarray(a[i], np.float32) for i in range(len(gt))])
    report(full_name, [np.asarray(b[i], np.float32) for i in range(len(gt))])
    for rule in rules:
        near, far = (float(v) / 100 for v in rule.split(":"))
        out, used = [], []
        for i in range(len(gt)):
            x, y = np.asarray(a[i], np.float32).copy(), np.asarray(b[i], np.float32)
            if len(y) != len(x):  # the length predicted on another machine can differ by a frame
                y = y[np.linspace(0, len(y) - 1, len(x)).round().astype(int)]
            w = wrists(fk, y)
            q = np.clip((far - np.linalg.norm(w[:, 0] - w[:, 1], axis=-1)) / (far - near), 0, 1)
            k = np.hanning(11)[1:-1]
            q = np.convolve(np.pad(q, 4, mode="edge"), k / k.sum(), mode="valid")[:, None]
            x[:, ARMS] += q * (y[:, ARMS] - x[:, ARMS])
            out.append(x)
            used.append(q.mean())
        name = f"{split_name} contact {rule}"
        print(f"{name}: {100 * np.mean(used):.0f} % of the frames", flush=True)
        report(name, out)
        save(f"{c}_{name}", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
