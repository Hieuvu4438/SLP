"""Are the fingers of one network better by themselves? The rotations of the 30 finger joints of one output are put on the body, arms and wrists of another, stretched to its
number of frames; everything else stays. Fingers of a network with the usual loss are the control for the mismatch of two networks. (CPU, validation, diagnosis only)
usage: finger_swap.py <corpus> <name=run dir of the bodies> <name=run dir of the fingers> [...]"""
import sys

import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import soke_protocol_scores

c, runs = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]
real = [np.asarray(t) for t in va.targets]
X = {}
for k, d in runs.items():
    z = np.load(f"{d}/predictions.npz")
    X[k] = [np.asarray(z[n], np.float32) for n in names]


def put(p, q):
    t = np.linspace(0, len(q) - 1, len(p))
    lo, w = np.floor(t).astype(int), (t % 1)[:, None]
    p = p.copy()
    p[:, 30:120] = (q[lo] * (1 - w) + q[np.minimum(lo + 1, len(q) - 1)] * w)[:, 30:120]
    return p


def score(p, t):
    import torch
    torch.set_num_threads(1)
    s = soke_protocol_scores(p, t)
    return np.stack([s["jpe_body"], (s["jpe_lhand"] + s["jpe_rhand"]) / 2, s["pa_body_ua"], (s["pa_lhand"] + s["pa_rhand"]) / 2], 1)


def table(P):
    parts = [range(k, min(k + 12, len(P))) for k in range(0, len(P), 12)]
    return np.concatenate(Parallel(16)(delayed(score)([P[i] for i in q], [real[i] for i in q]) for q in parts))


print(c, len(names), "clips;  Body  Hands  PA-Body(12)  PA-Hands;  difference to the body's own fingers", flush=True)
for a in X:
    own = table(X[a])
    print(f"body {a:10s} fingers {'own':10s} " + " ".join(f"{v:.3f}" for v in own.mean(0)), flush=True)
    for b in X:
        if b != a:
            s = table([put(p, q) for p, q in zip(X[a], X[b])])
            d = s - own
            print(f"body {a:10s} fingers {b:10s} " + " ".join(f"{v:.3f}" for v in s.mean(0)) + "   " + " ".join(f"{v:+.3f}+-{e:.3f}" for v, e in zip(d.mean(0), 1.96 * d.std(0) / len(d) ** .5)), flush=True)
