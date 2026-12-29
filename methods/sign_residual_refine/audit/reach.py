"""Do the hands go up to the face and out to the sides as often as people's, and in the right sentences? (CPU, validation, diagnosis)

A frame is `high` if a wrist is above the middle between neck and head joint, `wide` if a wrist is farther from the middle of the body
than 1.5 shoulder widths (half of the line between the shoulders = 1). Shown: share of frames of real clips and of a system; and over clips, how
often a clip whose person does it is also signed so by the system (found) against clips whose person never does (false).
usage: reach.py <corpus> <clips or 0> <system> ...
"""

import sys

import numpy as np
from common import split
from parts import outputs

from slp.evaluation.smplx_fk import default_fk

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
sp, fk = split(c), default_fk()
ids = np.arange(len(sp.inputs)) if not many else np.sort(np.random.default_rng(0).permutation(len(sp.inputs))[:many])


def reach(x):
    j = fk(np.asarray(x, np.float32))[0].cpu().numpy()
    neck, head, left, right, w = j[:, 12], j[:, 15], j[:, 16], j[:, 17], j[:, 20:22]
    up = head - neck
    high = (((w - neck[:, None]) * up[:, None]).sum(-1) > 0.5 * (up**2).sum(-1)[:, None]).any(1)
    side, half = left - right, np.linalg.norm(left - right, axis=-1) / 2
    out = np.abs(((w - (left + right)[:, None] / 2) * (side / (2 * half[:, None]))[:, None]).sum(-1)) / half[:, None]
    return high, (out > 1.5).any(1)


real = {i: reach(sp.targets[i]) for i in ids}
for n in names:
    z = outputs(c, n, sp)
    mine = {i: reach(z[i]) for i in ids if i in z}
    for k, what in enumerate(("high", "wide")):
        a, b = [real[i][k] for i in mine], [mine[i][k] for i in mine]
        did, does = np.array([q[4:-4].sum() >= 3 for q in a]), np.array([q[4:-4].sum() >= 3 for q in b])
        print(f"{c} {n:22s} {what}: frames, people {100 * np.concatenate(a).mean():5.1f} %, system {100 * np.concatenate(b).mean():5.1f} % | clips, people {100 * did.mean():.0f} %, system {100 * does.mean():.0f} % | found {100 * does[did].mean():.0f} %, false {100 * does[~did].mean():.0f} %", flush=True)
