"""What does the second training phase buy, and what does it do to the resting right wrist? The same network before and after it. (CPU, validation, a third of the clips, stored outputs)
Outputs of equal length are also mixed in pose space: does the rest go before the points do?
usage: rest_price.py <corpus> <after npz> <before npz>     both keyed by the index of the clip"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only

import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import soke_protocol_scores
from slp.evaluation.smplx_fk import default_fk

c, after, before = sys.argv[1:4]
va, fps = kit.split(c), 24 if c == "how2sign" else 25
I, w = list(range(0, len(va.targets), 3)), round(0.75 * fps)
real = [np.asarray(va.targets[i], np.float32) for i in I]
A, B = ([np.asarray(z[str(i)], np.float32) for i in I] for z in (np.load(after), np.load(before)))
fk = default_fk()


def score(P, T):
    import torch
    torch.set_num_threads(1)
    r = soke_protocol_scores(P, T)
    return np.stack([r["jpe_body"], (r["jpe_lhand"] + r["jpe_rhand"]) / 2, (r["pa_lhand"] + r["pa_rhand"]) / 2], 1)


def scores(X):
    parts = [list(range(k, min(k + 12, len(X)))) for k in range(0, len(X), 12)]
    return np.concatenate(Parallel(int(os.environ.get("JOBS", 8)))(delayed(score)([X[i] for i in q], [real[i] for i in q]) for q in parts))


def held(X):
    h = u = 0
    for p in X:
        j = fk(p)[0].numpy()
        r = j[:, 21] - j[:, 0]
        up, m = r[:, 1] > 0.05, np.zeros(len(r), bool)
        for a in range(len(r)):
            far = (np.linalg.norm(r[a:] - r[a], axis=-1) > 0.08) | ~up[a:]
            k = int(far.argmax()) if far.any() else len(r) - a
            if k >= w:
                m[a:a + k] = True
        h, u = h + m.sum(), u + up.sum()
    return 100 * h / u


same = all(len(a) == len(b) for a, b in zip(A, B))
for t, X in (("person", real), ("after", A), ("before", B)):
    print(f"{c:8s} {t:7s} length {np.median([len(x) / len(r) for x, r in zip(X, real)]):.3f}", flush=True)
sets = {"after": A, "before": B}
if same:
    sets |= {f"mix {k}": [(1 - k) * a + k * b for a, b in zip(A, B)] for k in (0.25, 0.5, 0.75)}
base = None
for t, X in sets.items():
    s = scores(X)
    base = s if base is None else base
    e = s - base
    print(f"{c:8s} {t:9s} Body Hands PA-Hands {s.mean(0).round(3)}  difference {e.mean(0).round(3)} +- {(e.std(0) / len(e) ** 0.5).round(3)}   held {held(X):.1f} %", flush=True)
print(f"{c:8s} person held {held(real):.1f} %")
