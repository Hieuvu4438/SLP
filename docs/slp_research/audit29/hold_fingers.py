"""How long do the fingers of the right hand keep one shape? Share of frames in which every joint, seen from the wrist, stays within 4 cm for 0.75 s while the hand is up;
and the pace of the fingers. The same measure as outputs/slp_research/win/hold_parts.py, for any corpus. (CPU, validation, every 6th clip of How2Sign, every 3rd elsewhere)
usage: hold_fingers.py <corpus> <name=run dir> [...]"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import kit
import numpy as np
import torch

from slp.evaluation.smplx_fk import default_fk

torch.set_num_threads(int(os.environ.get("T", 4)))
c, runs = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
fk, va = default_fk(), kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]


def held(x, up, near, least=18):
    n, h = len(x), np.zeros(len(x), bool)
    for a in range(n):
        far = (np.linalg.norm(x[a:] - x[a], axis=-1).max(1) > near) | ~up[a:]
        k = int(far.argmax()) if far.any() else n - a
        if k >= least:
            h[a : a + k] = True
    return h.mean()


for tag, d in (("person", None), *runs.items()):
    z, R = None if d is None else np.load(f"{d}/predictions.npz"), []
    for i in range(0, len(names), 6 if c == "how2sign" else 3):
        j, _, r = (a.numpy() for a in fk(np.asarray(va.targets[i]) if z is None else z[names[i]]))
        up, rel = (j[:, 21] - j[:, 0])[:, 1] > 0.05, r - r[:, :1]
        R.append([held(rel, up, 0.04), np.linalg.norm(np.diff(rel, axis=0), axis=-1).mean() * 24])
    h, v = np.mean(R, 0)
    print(f"{tag:8s} fingers hold one shape, 4 cm: {100 * h:.1f} %   finger pace {v:.3f} m/s", flush=True)
