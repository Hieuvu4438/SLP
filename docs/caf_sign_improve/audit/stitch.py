"""Do the seams between the tokens show? A token carries four frames. (CPU, validation)

Way from frame to frame, right and left wrist (from the pelvis), palms and fingers, by the place of the frame in its token, divided by
the mean way of the real clips. A person moves the same at every place. A step that is larger at the border of two tokens is a seam;
a large way everywhere at one frame but not at eight is shaking. Last column: how often the wrist turns round (sign of the step in
the main direction changes) per second, in moving frames.
usage: stitch.py <corpus> <clips> <system> ..."""

import sys

import numpy as np
from common import split
from parts import outputs, state


def steps(x):
    s = state(np.asarray(x))
    n = len(s["wrist"])
    parts = [s["wrist"][:, 1], s["wrist"][:, 0], s["palm"][:, 1].reshape(n, -1), s["tip"][:, 1].reshape(n, -1)]
    way = np.array([np.linalg.norm(np.diff(p, axis=0), axis=-1) for p in parts])  # parts, frames - 1
    w = s["wrist"][:, 1]
    d = np.diff(w, axis=0)
    turns = (d[1:] * d[:-1]).sum(-1) < 0
    far = np.linalg.norm(d[1:], axis=-1) + np.linalg.norm(d[:-1], axis=-1)
    return way, turns, far


if __name__ == "__main__":
    c, many, *names = sys.argv[1:]
    sp = split(c)
    outs = {n: outputs(c, n, sp) for n in names}
    there = lambda o, i: i in o if isinstance(o, dict) else i < len(o)  # noqa: E731
    ids = [i for i in range(len(sp.inputs)) if len(sp.targets[i]) >= 48 and all(there(o, i) and len(o[i]) >= 32 for o in outs.values())]
    ids = sorted(np.random.default_rng(0).choice(ids, min(int(many), len(ids)), replace=False).tolist())
    unit = None
    print(f"{c}, {len(ids)} clips: step by its place in the token (0-1, 1-2, 2-3, 3-0 = the border), real mean = 1")
    print(f"{'':28s}{'wrist right':28s}{'wrist left':28s}{'palm right':28s}{'fingers right':28s}turning round, %")
    for n, o in {"real": {i: sp.targets[i] for i in ids}, **outs}.items():
        by, turned = [[] for _ in range(4)], []
        for i in ids:
            way, turns, far = steps(o[i])
            for k in range(4):
                by[k].append(way[:, k::4][:, 1:-1])
            turned.append(np.stack([turns, far]))
        m = np.array([np.concatenate(b, 1).mean(1) for b in by])  # place, part
        unit = m.mean(0) if unit is None else unit
        t = np.concatenate(turned, 1)
        moving = t[1] > np.median(t[1])
        print(f"  {n:26s}" + "    ".join(" ".join(f"{v:5.2f}" for v in m[:, p] / unit[p]) for p in range(4)) + f"   {100 * t[0][moving].mean():5.1f}", flush=True)
