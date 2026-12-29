"""What is left of a beat on the frame grid: other periods as the noise level, and without the start of the clips. (CPU, validation)

grid_locked of src/slp/evaluation/metrics.py at periods 16 (every fourth token, the staggered clock), 8 and 4 (the token) and at 13 and 19,
which mean nothing for any system. All clips begin at frame 0 with the hands going up, so a system that always does this in the same way
seems to follow the grid; leaving out more frames at both ends tells the two apart.
usage: beat.py <corpus> <clips or 0> <system> ...
"""

import sys

import numpy as np
from common import split
from parts import outputs

from slp.evaluation.metrics import _persons, grid_locked

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
sp = split(c)
ids = np.arange(len(sp.inputs)) if not many else np.sort(np.random.default_rng(0).permutation(len(sp.inputs))[:many])
for n in names:
    z = outputs(c, n, sp)
    x = [p[0]["fingers"] for p in _persons([np.asarray(z[i], np.float32) for i in ids if i in z])]
    for ends in (8, 32):
        y = [q for q in x if len(q) > 2 * ends + 16]
        print(f"{c} {n:24s} fingers, {len(y)} clips without {ends:2d} frames at both ends: " + "  ".join(f"{p}: {grid_locked(y, p, ends):.2f}" for p in (16, 8, 4, 13, 19)), flush=True)
