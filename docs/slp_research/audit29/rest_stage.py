"""Where does the right wrist come to rest: codec, prototypes on the time line, or flow? (validation, a third of the clips, CPU, no training)
person | codec: the person through the codec and back | proto: the prototypes laid out, decoded without the flow, at the length of the output | out: the stored output of Residual
held = share of the frames with the wrist up in which it stays within 8 cm for 0.75 s or more (as in wrist_rest.py); the 95 % interval draws clips again.
usage: rest_stage.py <corpus> <run dir>"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only

import kit
import numpy as np
import torch

from methods.articulator_flow.infer import Generator

torch.set_num_threads(int(os.environ.get("T", 8)))
c, run = sys.argv[1:3]
va, fps = kit.split(c), 24 if c == "how2sign" else 25
pick, w = list(range(0, len(va.inputs), 3)), round(0.75 * fps)
z = np.load(f"{run}/predictions.npz")
out = [z[va.inputs[i]["name"].replace("/", "__")] for i in pick]
plans = [[a if isinstance(a, str) else a[0] for a in p] for p in json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]]
g = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", "cpu")


@torch.no_grad()
def codec(x):
    x = torch.as_tensor(np.asarray(x, np.float32))
    x = x[: len(x) // 4 * 4][None]
    fm = torch.ones(x.shape[:2], dtype=torch.bool)
    return g.codec.decode(g.codec.encode(x, fm, g.fk)[0], fm[:, ::4], g.fk).pose_133[0].numpy()


def held(x, up):
    n, h = len(x), np.zeros(len(x), bool)
    for a in range(n):
        far = (np.linalg.norm(x[a:] - x[a], axis=-1) > 0.08) | ~up[a:]
        k = int(far.argmax()) if far.any() else n - a
        if k >= w:
            h[a:a + k] = True
    return h.sum(), up.sum()


def measure(poses):
    H, P = [], []
    for x in poses:
        with torch.no_grad():
            j = g.fk.soke_to_rotmats_and_expr(torch.as_tensor(np.asarray(x, np.float32))[None], normalised=True)
            j = g.fk.forward_from_rotmats(j[0], j[2], chunk=4096)[0][0].numpy()
        r = j[:, 21] - j[:, 0]
        up = r[:, 1] > 0.05
        H.append(held(r, up))
        P.append(np.linalg.norm(np.diff(r, axis=0), axis=-1).mean() * fps)
    return np.array(H, float), np.array(P)


sets = dict(person=[va.targets[i] for i in pick])
sets["codec"] = [codec(x) for x in sets["person"]]
sets["proto"] = g([va.inputs[i] for i in pick], [plans[i] for i in pick], frames=[len(x) for x in out], batch=16, bare=True)
sets["out"] = out
R = {k: measure(v) for k, v in sets.items()}
rng = np.random.default_rng(0)
B = rng.integers(0, len(pick), (1000, len(pick)))
s = {k: 100 * H[B, 0].sum(1) / H[B, 1].sum(1) for k, (H, _) in R.items()}
for k, (H, P) in R.items():
    print(f"{c:9s} {k:7s} held {100 * H[:, 0].sum() / H[:, 1].sum():5.1f} %   pace {P.mean():.3f} m/s", flush=True)
for a, b in (("codec", "person"), ("proto", "codec"), ("out", "proto"), ("out", "person")):
    d = s[a] - s[b]
    print(f"{c:9s} {a} - {b}: {d.mean():+.1f} points [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]", flush=True)
