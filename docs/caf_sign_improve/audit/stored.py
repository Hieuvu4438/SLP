"""Scores of stored outputs, as score.py does it. (CPU)     usage: stored.py <corpus> <name of the file in pred/ without the corpus> ..."""

import sys

import kit
import numpy as np

c, *names = sys.argv[1:]
S = kit.Scorer(c)
for n in names:
    p = np.load(f"outputs/caf_improve/pred/{c}_{n}.npz")
    S(n, [p[str(i)] for i in range(len(p.files))])
