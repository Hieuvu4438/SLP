"""Does the network better every part of the body, or make some worse than the prototypes laid out? (CPU, validation, diagnosis)

A part (its joint rotations over the whole clip) of one output is taken from another, stretched to the same number of frames.
usage: part_swap.py <corpus> <output> <other output> [clips=600]
"""

import sys

import kit
import numpy as np
import torch
from parts import PART, outputs

c, a, b = sys.argv[1:4]
many = int(sys.argv[4]) if len(sys.argv) > 4 else 600
torch.set_num_threads(10)
va, fk = kit.split(c), kit.fk_model("cpu")
A, B = outputs(c, a, va), outputs(c, b, va)
ids = np.random.default_rng(1).permutation(sorted(set(A) & set(B)))[:many].tolist()
gt = [np.asarray(va.targets[i], np.float32) for i in ids]
arm = [q for p in ("shoulder_R", "shoulder_L", "elbow_R", "elbow_L", "wrist_R", "wrist_L") for q in PART[p]]
trunk = [q for q in range(10) if q not in arm]
D = lambda q: [3 * j + k for j in q for k in range(3)]  # noqa: E731
SETS = {"nothing": [], "trunk, neck, collars": D(trunk), "arms": D(arm), "fingers": list(range(30, 120)), "arms, fingers": D(arm) + list(range(30, 120)), "everything": list(range(133))}
first = None
for name, dims in SETS.items():
    x = []
    for i in ids:
        p, q = np.asarray(A[i], np.float32).copy(), np.asarray(B[i], np.float32)
        t = np.linspace(0, len(q) - 1, len(p))
        lo, w = np.floor(t).astype(int), (t % 1)[:, None]
        q = q[lo] * (1 - w) + q[np.minimum(lo + 1, len(q) - 1)] * w
        p[:, dims] = q[:, dims]
        x.append(p)
    s = kit.dtw(fk, x, gt)
    first = first or s
    d = [u - v for u, v in zip(s, first)]
    print(f"{c} {a} with this from {b}: {name:22s} Body {s[0].mean():.3f} ({d[0].mean():+.3f} ± {1.96 * d[0].std() / len(d[0]) ** 0.5:.3f})  Hand {s[1].mean():.3f} ({d[1].mean():+.3f} ± {1.96 * d[1].std() / len(d[1]) ** 0.5:.3f})", flush=True)
