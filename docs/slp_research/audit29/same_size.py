"""Is the gain of one run only a smaller motion? Every clip of both runs is scaled around its own mean pose to the wrist range of the other, then scored. (CPU, validation)
usage: same_size.py <corpus> <control run dir> <pilot run dir>"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only, also for the workers

import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import _persons, soke_kinematics, soke_protocol_scores

JOBS = int(os.environ.get("JOBS", 8))  # about 1.1 GB each; 18 ran the machine out of memory twice on 30/12

c, dirs = sys.argv[1], sys.argv[2:4]
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]
real = [np.asarray(t) for t in va.targets]


def read(d):
    z = np.load(f"{d}/predictions.npz")
    return [np.asarray(z[n]) for n in names]


def scale(X, f):
    return [x.mean(0) + f * (x - x.mean(0)) for x in X]


def spreads(X):
    """how far each wrist goes in every clip [N, 2], as in the official wrist range"""
    def one(q):
        import torch
        torch.set_num_threads(1)
        return [[np.sqrt(((w - w.mean(0)) ** 2).sum(-1).mean()) for w in (p[2][:, 0], p[2][:, 1])] for p in _persons([X[i] for i in q])]
    return np.array(sum(Parallel(JOBS)(delayed(one)(range(k, min(k + 30, len(X)))) for k in range(0, len(X), 30)), []))


def size(X):
    return np.median(spreads(X) / np.maximum(person, 1e-4), 0)


def score(p, t):
    import torch
    torch.set_num_threads(1)
    s = soke_protocol_scores(p, t)
    return np.stack([s["jpe_body"], (s["jpe_lhand"] + s["jpe_rhand"]) / 2, s["pa_body_ua"], (s["pa_lhand"] + s["pa_rhand"]) / 2], 1)


def table(X):
    parts = [range(k, min(k + 12, len(X))) for k in range(0, len(X), 12)]
    return np.concatenate(Parallel(JOBS)(delayed(score)([X[i] for i in q], [real[i] for i in q]) for q in parts))


def speed(X):
    return {n: float(np.mean(v)) for n, v in soke_kinematics([X[i] for i in range(0, len(X), 5)]).items()}


def match(X, aim):
    """one factor for the whole corpus: the mean of the two wrist ranges becomes `aim`"""
    lo, hi = 0.5, 1.8
    for _ in range(8):
        f = (lo + hi) / 2
        lo, hi = (f, hi) if np.mean(size(scale(X, f))) < aim else (lo, f)
    return (lo + hi) / 2


person = spreads(real)
A, B = read(dirs[0]), read(dirs[1])
a, b = np.mean(size(A)), np.mean(size(B))
fa, fb, k0 = match(A, b), match(B, a), speed(real)
print(c, len(names), "clips;  Body  Hands  PA-Body(12)  PA-Hands;  wrist range left right;  speeds against the person", flush=True)
S = {}
for tag, X in (("control", A), ("pilot", B), (f"control x{fa:.3f}", scale(A, fa)), (f"pilot x{fb:.3f}", scale(B, fb))):
    S[tag], k, r = table(X), speed(X), size(X)
    print(f"{tag:16s} " + " ".join(f"{v:.3f}" for v in S[tag].mean(0)) + f"   {r[0]:.3f} {r[1]:.3f}   " + " ".join(f"{n} {k[n] / k0[n]:.2f}" for n in k), flush=True)
t = list(S)
for x, y, w in ((t[1], t[0], "as they are"), (t[1], t[2], "both small"), (t[3], t[0], "both large")):
    d = S[x] - S[y]
    print(f"pilot - control, {w:11s} " + " ".join(f"{v:+.3f}+-{e:.3f}" for v, e in zip(d.mean(0), 1.96 * d.std(0) / len(d) ** .5)), flush=True)
