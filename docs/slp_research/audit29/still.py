"""How much of a clip is spent holding one pose? Longest stretch and share of frames in which every joint of the right hand stays near one place for 0.75 s or more, only while the hand is up. (CPU, validation)
usage: still.py <corpus> <name=run dir> [...]"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only, also for the workers

import kit
import numpy as np
from joblib import Parallel, delayed

c, runs = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]
real = [np.asarray(t) for t in va.targets]
FPS = 25 if c != "how2sign" else 24
NEAR = 0.08  # m. 0.02 found nothing, not even the two clips a viewer had marked
LOW = 0.05  # a wrist this far above the pelvis is up, not at rest


def one(q):
    import torch
    torch.set_num_threads(1)
    out = []
    from slp.evaluation.smplx_fk import default_fk
    fk = default_fk()
    for q_ in q:
        j, _, r = (a.cpu().numpy() for a in fk(np.asarray(q_)))
        x = r - j[:, :1]  # the 21 joints of the right hand from the pelvis
        wrist = j[:, 21] - j[:, 0]
        up, n, best, held = wrist[:, 1] > LOW, len(x), 0, np.zeros(len(x), bool)
        for a in range(n):  # from frame a on: how long do all joints of the hand stay within NEAR of where they are now
            far = (np.linalg.norm(x[a:] - x[a], axis=-1).max(1) > NEAR) | ~up[a:]
            k = int(far.argmax()) if far.any() else n - a
            best = max(best, k)
            if k >= 0.75 * FPS:
                held[a:a + k] = True
        out.append((best / FPS, float(held.mean())))
    return out


def table(X):
    return np.array(sum(Parallel(3)(delayed(one)(X[k:k + 40]) for k in range(0, len(X), 40)), []))


T = {}
for n, d in {"person": None, **runs}.items():
    z = None if d is None else np.load(f"{d}/predictions.npz")
    t = T[n] = table(real if z is None else [np.asarray(z[k]) for k in names])
    print(f"{c} {n:14s} longest hold {t[:, 0].mean():.3f} s, clips with a hold over 0.75 s {100 * (t[:, 0] > 0.75).mean():.1f} %, share of frames held {100 * t[:, 1].mean():.1f} %", flush=True)
keys = list(runs)
for a, b in zip(keys[::2], keys[1::2]):
    d = T[b] - T[a]
    print(f"{b} - {a}: longest hold {d[:, 0].mean():+.3f} +- {1.96 * d[:, 0].std() / len(d) ** .5:.3f} s, share held {100 * d[:, 1].mean():+.2f} +- {196 * d[:, 1].std() / len(d) ** .5:.2f} %", flush=True)
