"""Is a gain in PA-Hands only a calmer hand? The fingers of every clip of the pilot are spread around their own mean until they move as much as in the control, then scored; the control is also calmed to the pilot. (CPU, validation)
usage: finger_restore.py <corpus> <control run dir> <pilot run dir> [...]"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only, also for the workers

import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import soke_protocol_scores

JOBS = int(os.environ.get("JOBS", 8))
c, dirs = sys.argv[1], sys.argv[2:]
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]
real = [np.asarray(t) for t in va.targets]
F = slice(30, 120)


def read(d):
    z = np.load(f"{d}/predictions.npz")
    return [np.asarray(z[n]) for n in names]


def width(x):
    return np.sqrt((x[:, F].std(0) ** 2).sum())


def spread(x, s):
    y = x.copy()
    m = x[:, F].mean(0, keepdims=True)
    y[:, F] = m + s * (x[:, F] - m)
    return y


def score(P, T):
    import torch
    torch.set_num_threads(1)
    r = soke_protocol_scores(P, T)
    return np.stack([r["jpe_body"], (r["jpe_lhand"] + r["jpe_rhand"]) / 2, (r["pa_lhand"] + r["pa_rhand"]) / 2], 1)


def scores(X):
    parts = [list(range(k, min(k + 12, len(X)))) for k in range(0, len(X), 12)]
    return np.concatenate(Parallel(JOBS)(delayed(score)([X[i] for i in q], [real[i] for i in q]) for q in parts))


C = read(dirs[0])
base = scores(C)
print(f"{c} {len(C)} clips   Body Hands PA-Hands")
print(f"control                      {base.mean(0).round(3)}", flush=True)
for d in dirs[1:]:
    X = read(d)
    k = np.array([width(a) / max(width(b), 1e-3) for a, b in zip(C, X)]).clip(0.5, 2)
    one = np.mean([width(a) for a in C]) / np.mean([width(b) for b in X])
    for label, Y, ref in (("as it is", X, base), (f"one factor x{one:.2f}", [spread(x, one) for x in X], base), (f"clip by clip x{np.median(k):.2f}", [spread(x, s) for x, s in zip(X, k)], base)):
        s = scores(Y)
        e = s - ref
        print(f"{d.split('/')[-2]:22s} {label:22s} {s.mean(0).round(3)}  " + "  ".join(f"{a:+.3f}+-{b:.3f}" for a, b in zip(e.mean(0), 1.96 * e.std(0) / len(e) ** .5)), flush=True)
    calm = scores([spread(x, 1 / s) for x, s in zip(C, k)])
    e = calm - base
    print(f"{'control':22s} {'as calm as the pilot':22s} {calm.mean(0).round(3)}  " + "  ".join(f"{a:+.3f}+-{b:.3f}" for a, b in zip(e.mean(0), 1.96 * e.std(0) / len(e) ** .5)), flush=True)
