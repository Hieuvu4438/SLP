"""Mean of the stored motions of several networks, scored with every official column (Body, Hands, PA). (CPU, validation)
usage: mix.py <corpus> <name>=<run>+<run>... ...    run = <experiment>:<seed>; the clip is as long as the mean of the lengths, no length is chosen on a score"""
import glob
import sys

import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import soke_kinematics, soke_protocol_scores

c, sets = sys.argv[1], [q.split("=", 1) for q in sys.argv[2:]]
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]


def stored(run):
    e, s = run.split(":")
    hit = [f for f in glob.glob(f"outputs/runs/{e}/*/seed{s}_*/predictions.npz") if f"name: {c}_smplx" in open(f.replace("predictions.npz", "config.yaml")).read()]
    assert len(hit) == 1, (run, hit)
    z = np.load(hit[0])
    return [z[n] for n in names]


def stretch(v, n):
    t = np.linspace(0, len(v) - 1, n)
    a = np.floor(t).astype(int).clip(0, max(len(v) - 2, 0))
    f = (t - a)[:, None]
    return v[a] * (1 - f) + v[np.minimum(a + 1, len(v) - 1)] * f


def score(p, t):
    import torch
    torch.set_num_threads(1)
    s = soke_protocol_scores(p, t)
    return np.stack([s["jpe_body"], (s["jpe_lhand"] + s["jpe_rhand"]) / 2, s["pa_body_ua"], (s["pa_lhand"] + s["pa_rhand"]) / 2], 1)


def table(X):
    parts = [range(k, min(k + 12, len(X))) for k in range(0, len(X), 12)]
    return np.concatenate(Parallel(18)(delayed(score)([X[i] for i in q], [np.asarray(va.targets[i]) for i in q]) for q in parts))


def speed(X):
    k = soke_kinematics([X[i] for i in range(0, len(X), 5)])
    return {n: float(np.mean(v)) for n, v in k.items()}


real, total = speed([np.asarray(t) for t in va.targets]), sum(map(len, va.targets))
print(c, len(names), "clips;  Body  Hands  PA-Body(12)  PA-Hands;  length;  kinematics against the person", flush=True)
first = None
for name, runs in sets:
    R = [stored(r) for r in runs.split("+")]
    X = [np.mean([stretch(v, round(np.mean([len(w) for w in q]))) for v in q], 0) if len(q) > 1 else q[0] for q in zip(*R)]
    s = table(X)
    first = s if first is None else first
    d = s - first
    k = speed(X)
    print(f"{name:12s} {len(R)} net  " + " ".join(f"{v:.3f}" for v in s.mean(0)) + "   " + " ".join(f"{v:+.3f}+-{e:.3f}" for v, e in zip(d.mean(0), 1.96 * d.std(0) / len(d) ** .5))
          + f"   {sum(map(len, X)) / total:.3f}   " + " ".join(f"{n} {k[n] / real[n]:.2f}" for n in k), flush=True)
