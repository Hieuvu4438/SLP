"""Does an output win on Hand by fingers that pulse with the four frames of a token, so that DTW may choose the best of them? The fingers are
smoothed over `frames` frames (a mean over a sliding window) and scored again; real information about hand shapes is slower than that. (CPU)
usage: pulse.py <corpus> <frames> <output> ...      outputs as in outputs/caf_improve/pred without the corpus"""

import sys

import kit
import numpy as np
from scipy.ndimage import uniform_filter1d

c, w, S = sys.argv[1], int(sys.argv[2]), kit.Scorer(sys.argv[1])
for n in sys.argv[3:]:
    z = np.load(f"outputs/caf_improve/pred/{c}_{n}.npz")
    out = []
    for i in range(len(z.files)):
        x = z[str(i)].copy()
        x[:, 30:120] = uniform_filter1d(x[:, 30:120], w, axis=0, mode="nearest")
        out.append(x)
    S(f"{n}_fingers_smoothed{w}", out)
