"""Scores of finger_in_loop.py on its own clips: in the loop against after the last step alone. (CPU, validation)
usage: finger_in_loop_score.py <corpus> <out dir of finger_in_loop.py>"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only, also for the workers

import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import soke_protocol_scores

c, d = sys.argv[1:3]
va, ids = kit.split(c), json.load(open(f"{d}/ids.json"))
names, real = [va.inputs[i]["name"].replace("/", "__") for i in ids], [np.asarray(va.targets[i]) for i in ids]


def score(P, T):
    import torch
    torch.set_num_threads(1)
    r = soke_protocol_scores(P, T)
    return np.stack([r["jpe_body"], (r["jpe_lhand"] + r["jpe_rhand"]) / 2, (r["pa_lhand"] + r["pa_rhand"]) / 2], 1)


def width(X):
    return np.array([np.sqrt((x[:, 30:120].std(0) ** 2).sum()) for x in X])


S, W = {}, {}
for t in ("residual", "last_step", "in_loop_before_last", "in_loop"):
    z = np.load(f"{d}/{t}/predictions.npz")
    X = [np.asarray(z[n]) for n in names]
    S[t] = np.concatenate(Parallel(int(os.environ.get("JOBS", 8)))(delayed(score)(X[k:k + 12], real[k:k + 12]) for k in range(0, len(X), 12)))
    W[t] = width(X)
    print(f"{t:22s} Body Hands PA-Hands {S[t].mean(0).round(3)}  finger range {100 * W[t].mean() / width(real).mean():.1f} % of the person", flush=True)
for a, b in (("last_step", "residual"), ("in_loop", "residual"), ("in_loop_before_last", "residual"), ("in_loop", "last_step")):
    e = S[a] - S[b]
    print(f"{a} - {b}: " + "  ".join(f"{m:+.4f}+-{s:.4f}" for m, s in zip(e.mean(0), 1.96 * e.std(0) / len(e) ** .5)) + f"   finger range {100 * W[a].mean() / W[b].mean():.1f} %", flush=True)
