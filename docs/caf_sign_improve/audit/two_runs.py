"""Body and arms of one run with the fingers of another: which run is right about what? Same clip lengths, no refitting. (CPU, validation)

usage: two_runs.py <corpus> <run A> <run B>   (names as in outputs/caf_improve/pred)   -> scores of A, B, A body + B fingers, B body + A fingers"""

import sys

import kit
import numpy as np

c, a, b = sys.argv[1:4]
A, B = ({int(k): z[k] for k in z.files} for z in (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (a, b)))
S, n = kit.Scorer(c), len(A)
mix = lambda P, Q: [np.concatenate([P[i][:, :30], Q[i][:, 30:120], P[i][:, 120:]], 1) for i in range(n)]
for name, p in ((f"body {a} + fingers {b}", mix(A, B)), (f"body {b} + fingers {a}", mix(B, A))):
    print(S(name, p), flush=True)
