"""Does the arm stop where the person moves on? Right and left wrist from the pelvis: share of frames within 8 cm for 0.75 s or more while up, path per second, how far the wrist travels in 0.75 s. (CPU, validation, a third of the clips)
usage: wrist_rest.py <corpus> <name=run dir> [...]"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only

import kit
import numpy as np
import torch

from slp.evaluation.smplx_fk import default_fk

torch.set_num_threads(4)
fk, c = default_fk(), sys.argv[1]
va, fps = kit.split(c), 24 if c == "how2sign" else 25
names = [x["name"].replace("/", "__") for x in va.inputs]
pick, w = range(0, len(names), 3), round(0.75 * fps)


def held(x, up):
    n, h = len(x), np.zeros(len(x), bool)
    for a in range(n):
        far = (np.linalg.norm(x[a:] - x[a], axis=-1) > 0.08) | ~up[a:]
        k = int(far.argmax()) if far.any() else n - a
        if k >= w:
            h[a:a + k] = True
    return h.sum(), up.sum()


for tag, d in [("person", None)] + [x.split("=", 1) for x in sys.argv[2:]]:
    z = None if d is None else np.load(f"{d}/predictions.npz")
    H, P, S = np.zeros((2, 2)), [[], []], [[], []]
    for i in pick:
        j = fk(np.asarray(va.targets[i] if z is None else z[names[i]]))[0].numpy()
        for s, k in enumerate((21, 20)):
            x = j[:, k] - j[:, 0]
            up = x[:, 1] > 0.05
            H[s] += held(x, up)
            if up.sum() > 1:
                P[s].append(np.linalg.norm(np.diff(x, axis=0), axis=-1)[up[1:]].mean() * fps if up[1:].any() else 0)
            if len(x) > w:
                q = np.linalg.norm(x[w:] - x[:-w], axis=-1)[up[:-w]]
                S[s] += list(q)
    print(f"{c:9s} {tag:10s} " + "   ".join(f"{n}: up {100 * H[s, 1] / sum(len(va.targets[i]) if z is None else len(z[names[i]]) for i in pick):.0f} %, held {100 * H[s, 0] / H[s, 1]:.1f} % of it, pace {np.mean(P[s]):.3f} m/s, moved after 0.75 s median {np.median(S[s]):.3f} p90 {np.percentile(S[s], 90):.3f} m" for s, n in enumerate(("right", "left"))), flush=True)
