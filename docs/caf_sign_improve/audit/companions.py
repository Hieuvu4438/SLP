"""The companions of DTW-JPE from the official module (src/slp/evaluation/metrics.py) on stored validation outputs. (CPU)
usage: companions.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs)"""

import sys

import numpy as np
from common import split
from parts import outputs

from slp.evaluation import evaluate

NAMES = ["length_ratio", "wrist_range_left", "wrist_range_right", "part_error_arms", "part_error_palms", "part_error_fingers", "part_error_all", "nearness_body", "nearness_arms", "nearness_hands"]
c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va = split(c)
Z = {n: outputs(c, n, va) for n in names}
ids = sorted(set.intersection(*[set(z) for z in Z.values()]))
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
real = [np.asarray(va.targets[i], np.float32) for i in ids]
for n in names:
    r = evaluate([np.asarray(Z[n][i], np.float32) for i in ids], real, NAMES)
    print(f"{c} {n:28s} {len(ids)} clips  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
