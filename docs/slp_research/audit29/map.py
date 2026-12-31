"""Every stored output of a corpus on one map: DTW-JPE as it is, and after its movement was made as large as Residual's. (CPU, validation, diagnosis)

Smaller movement lowers DTW-JPE by itself, so a list of raw scores mixes two things: how much a change moves less, and how much more it knows. Each of the 12
body joints is spread by a factor of its own, the hands around the wrist by one (iso.py). Outputs of another length are comparable only among themselves.
usage: map.py <corpus> <out.json> [only=<text in the name>]"""
import json
import sys
from pathlib import Path

import numpy as np
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points

c, out = sys.argv[1], Path(sys.argv[2])
opt = dict(a.split("=") for a in sys.argv[3:])
o, b, h, ids = load(c, "GT")
r = np.arange(len(ids))
real = np.array([np.linalg.norm(b[o[k]:o[k + 1], 5:7].std(0), axis=-1) for k in r]).clip(1e-3)
done = json.loads(out.read_text()) if out.exists() else {}
D = Path("outputs/caf_improve/pred")
names = sorted(f.stem[len(c) + 1:] for f in D.glob(f"{c}_*.npz") if not f.stem.endswith("_clips") and opt.get("only", "") in f.stem)
names = ["own_residual", *[n for n in names if n != "own_residual"]]


def spread(p, x, s):
    y = x.copy()
    for u in r:
        m = x[p[u]:p[u + 1]].mean(0, keepdims=True)
        y[p[u]:p[u + 1]] = m + s * (x[p[u]:p[u + 1]] - m)
    return y


want = None
for n in names:
    if n in done and want:
        continue
    z = np.load(D / f"{c}_{n}.npz")
    if set(z.files) != {str(int(i)) for i in ids} or z[z.files[0]].ndim != 2 or z[z.files[0]].shape[1] != 133:
        continue
    X = [z[str(int(i))] for i in ids]
    J = sum(Parallel(6)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    p = np.cumsum([0] + [len(q[0]) for q in J])
    x, y = np.concatenate([q[0] for q in J]).astype(np.float32), np.concatenate([q[1] for q in J]).astype(np.float32)
    s = body_hands(pairs(x, y, p, b, h, o, r, r))
    a = float(np.mean([(np.linalg.norm(x[p[k]:p[k + 1], 5:7].std(0), axis=-1) / real[k]).clip(0, 4).mean() for k in r]))
    f = float(np.mean([np.linalg.norm(y[p[k]:p[k + 1]].reshape(p[k + 1] - p[k], -1, 3).std(0), axis=-1).mean() for k in r]))
    m = np.mean([np.linalg.norm(x[p[k]:p[k + 1]].std(0), axis=-1) for k in r], 0).clip(1e-5)  # how much each body joint moves
    want = want or (m, f)
    q = s if n == names[0] else body_hands(pairs(spread(p, x, (want[0] / m)[None, :, None].astype(np.float32)), spread(p, y, want[1] / f), p, b, h, o, r, r))
    done[n] = dict(body=float(s[:, 0].mean()), hands=float(s[:, 1].mean()), amplitude=a, turning=f / want[1], length=float(p[-1] / o[-1]), same_body=float(q[:, 0].mean()), same_hands=float(q[:, 1].mean()))
    v = done[n]
    print(f"{n:60s} {v['body']:.3f} {v['hands']:.3f}  amplitude {a:.2f} hands {v['turning']:.2f} length {v['length']:.3f}  same size {v['same_body']:.3f} {v['same_hands']:.3f}", flush=True)
    out.write_text(json.dumps(done, indent=1))
print("finished")
