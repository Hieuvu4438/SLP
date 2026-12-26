"""What does it cost in DTW to give a generated motion the pace of real signing? (CPU, validation, diagnosis, nothing is trained)

The motion is split at 1 Hz; the fast part is multiplied by g (rotation vectors, small angles assumed).
usage: pace_cost.py <corpus> <output> ...
"""

import sys

import kit
import numpy as np
import torch
from parts import outputs
from scipy.ndimage import gaussian_filter1d

c, names = sys.argv[1], sys.argv[2:]
FPS = dict(phoenix=25, csl=30, how2sign=24)[c]
torch.set_num_threads(6)
va, fk = kit.split(c), kit.fk_model("cpu")
P = {n: outputs(c, n, va) for n in names}
ids = np.random.default_rng(1).permutation(sorted(set.intersection(*(set(p) for p in P.values()))))[:300].tolist()
gt = [np.asarray(va.targets[i], np.float32) for i in ids]
sigma = 0.1874 * FPS  # a Gaussian whose gain is 0.5 at 1 Hz


def measures(seqs):
    """travel of a wrist in 0.2 s, travel of the finger tips against the wrist, spread of the wrist; right hand, metres, middle 80 % of each clip"""
    out, k = [], round(0.2 * FPS)
    for x in seqs:
        b, h = (v.numpy() for v in kit.joints(fk, torch.from_numpy(x)))
        a = len(x) // 10
        w, f = b[a : len(x) - a, 6] - b[a : len(x) - a, 1:3].mean(1), h[a : len(x) - a, 1][:, [4, 8, 12, 16, 20]]
        out.append([np.linalg.norm(w[k:] - w[:-k], axis=-1).mean(), np.linalg.norm(f[k:] - f[:-k], axis=-1).mean(), w.std(0).mean()])
    return np.array(out).mean(0)


with torch.no_grad():
    real = measures(gt)
    for n in names:
        x = [np.asarray(P[n][i], np.float32) for i in ids]
        ref = None
        for label, g, h in [("as it is", 1, 1), *((f"fast part x {g}", g, 1) for g in (1.25, 1.5, 1.75, 2.0)), ("everything x 1.25", 1.25, 1.25)]:
            y = []
            for q in x:
                s, z = gaussian_filter1d(q[:, :120], sigma, axis=0, mode="nearest"), q.copy()
                z[:, :120] = s.mean(0) + h * (s - s.mean(0)) + g * (q[:, :120] - s)
                y.append(z)
            b, d = kit.dtw(fk, y, gt)
            ref = ref or (b, d)
            m, e = measures(y) / real, lambda v: 1.96 * v.std() / len(v) ** 0.5
            print(f"{c} {n:22s} {label:18s} Body {b.mean():.3f} ({(b - ref[0]).mean():+.3f} ± {e(b - ref[0]):.3f})  Hand {d.mean():.3f} ({(d - ref[1]).mean():+.3f} ± {e(d - ref[1]):.3f})  | wrist pace {m[0]:.2f}  finger pace {m[1]:.2f}  wrist spread {m[2]:.2f}", flush=True)
