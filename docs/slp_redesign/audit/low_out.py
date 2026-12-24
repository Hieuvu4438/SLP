"""Stored output with trunk, arms (and face) low-passed at several frequencies. (CPU)  usage: low_out.py <corpus> <system> <hz> ..."""

import sys
import numpy as np
from final import Natural, movement, moving
from jitter import low
from kit import Scorer, fk_model, split
from parts import outputs

c, name, *hz = sys.argv[1:]
va, S, cpu = split(c), Scorer(c), fk_model("cpu")
gt = [np.asarray(t, np.float32) for t in va.targets]
natural, ref, z = Natural(c, cpu, gt), {i: movement(cpu, x) for i, x in enumerate(gt)}, outputs(c, name, va)
U = [*range(30), *range(120, 133)]
for h in map(float, hz):
    y = []
    for i in range(len(gt)):
        x = np.array(z[i], np.float32)
        if h:
            x[:, U] = low(x[:, U], h)
        y.append(x)
    S(f"{name} low {h}", y)
    print("      ", {k: round(float(b), 3) for k, b in (natural(range(len(y)), y) | moving(cpu, dict(enumerate(y)), ref)).items()}, flush=True)
