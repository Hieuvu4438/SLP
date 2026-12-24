"""Proposal14's central failure on our arms: clips where the wrists stay under 15 cm for three frames. (CPU)

usage: hands_meet.py <corpus> <arm> [arm ...]     (`free` = V23)
recall = share of GT clips with the event whose output also has it; false = outputs with the event where GT has none.
"""
import sys

import numpy as np
import torch
from common import load, split

from slp.evaluation.smplx_fk import SMPLXJoints

c, *arms = sys.argv[1:]
torch.set_num_threads(6)
fk = SMPLXJoints(device="cpu")
va = split(c)


@torch.no_grad()
def gap(x):
    """Smallest wrist distance (cm) that is held for three consecutive frames."""
    j = np.asarray(fk(np.asarray(x, np.float32))[0])
    d = 100 * np.linalg.norm(j[:, 20] - j[:, 21], axis=-1)
    return min(max(d[i : i + 3]) for i in range(max(1, len(d) - 2)))


g = np.array([gap(x) for x in va.targets])
y = g < 15
print(c, "clips", len(g), "GT with event", y.sum(), "| median held gap on those clips", round(float(np.median(g[y])), 1))
for a in arms:
    z = load(f"{c}_{a}")
    p = np.array([gap(z[i]) for i in range(len(g))])
    h = p < 15
    print(f"{a:10s} event in {h.sum():4d} clips | recall {100 * (h & y).sum() / y.sum():5.1f}% ({(h & y).sum()}/{y.sum()})  false {(h & ~y).sum():4d} | median held gap where GT has the event {np.median(p[y]):.1f} cm")
