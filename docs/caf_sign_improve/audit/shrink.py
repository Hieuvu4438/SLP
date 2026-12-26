"""Is a better DTW only a smaller motion? Every clip is drawn towards its own mean pose by the given factors and scored. (CPU)

usage: shrink.py <corpus> <output> <factor> ...   (names as in parts.outputs; 1 = unchanged)"""

import sys

import kit
import numpy as np
from common import split
from parts import outputs

c, name, factors = sys.argv[1], sys.argv[2], [float(q) for q in sys.argv[3:]]
va, S, first = split(c), kit.Scorer(c), None
z = outputs(c, name, va)
z = [np.asarray(z[i], np.float32) for i in range(len(z))]
for f in factors:
    S(f"{name} x {f}", [x.mean(0) + f * (x - x.mean(0)) for x in z])
    first = first or S.last
    print("   against the first:", "  ".join(f"{k} {(np.asarray(S.last[k], float) - np.asarray(first[k], float)).mean():+.3f}" for k in ("body", "hand")), flush=True)
