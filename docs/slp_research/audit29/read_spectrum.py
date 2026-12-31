"""At every speed: what the sentence decides (two people, one sentence) and what a system reads of it. (one GPU process + CPU, CSL validation)
Systems: Residual with its own plan, with the real plan (diagnosis), with the real plan of ANOTHER sentence's words left out; a second person. Latents of the frozen codec, cosines over the clip.
"""
import json

import kit
import numpy as np
import torch
from scipy.fft import dct

from methods.articulator_flow.infer import Generator

KM = 24
va = kit.split("csl")
V = torch.load("outputs/chereme_anchor_flow/v20/cache_caget/csl/val.pt", map_location="cpu", weights_only=True)
at = {n: k for k, n in enumerate(V["names"])}


def coef(z, k=KM):
    q = dct(np.asarray(z, np.float64), axis=0, norm="forward")[:k]
    return np.pad(q, ((0, k - len(q)), (0, 0)))


Zt = [V["y"][at[r["name"]]].float().numpy() for r in va.inputs]
true = np.stack([coef(z) for z in Zt])
own_f = np.load("outputs/caf_improve/pred/csl_own_residual.npz")
n_own = [len(own_f[str(i)]) for i in range(len(va.inputs))]
L = lambda f: (lambda d: d["val"] if isinstance(d, dict) else d)(json.load(open(f"outputs/caf_improve/plans/{f}.json")))  # noqa: E731
g = Generator("outputs/caf_improve/ckpt/csl/residual.pt", "cuda")
S = {}
for tag, plan in (("own plan", L("csl")), ("plan learned from glosses", L("csl_glossplan")), ("real plan", L("csl_oracle"))):
    S[tag] = np.stack([coef(z.numpy()) for z in g(va.inputs, [[a if isinstance(a, str) else a[0] for a in q] for q in plan], frames=n_own, latents=True, batch=64)])
of = {}
for i, r in enumerate(va.inputs):
    of.setdefault(r["text"], []).append(i)
two = [(v[0], v[1]) for v in of.values() if len(v) > 1]
c = np.load("/dev/shm/review29/ceiling_csl.npz")
parts = {"trunk": slice(0, 32), "arms and hands": slice(32, 128)}
line = lambda v: " ".join(f"{100 * x:4.0f}" for x in v)  # noqa: E731


def r2(p, t, d):
    v = ((t - true.mean(0)) ** 2)[:, :, d].sum((0, 2))
    return 1 - ((p - t) ** 2)[:, :, d].sum((0, 2)) / v


def cor(p, t, d):
    """share of the variance that the output would explain at its best size: squared correlation over all entries, scaled by entry"""
    s = true.std(0) + 1e-9
    a, b = ((p - p.mean(0)) / s)[:, :, d], ((t - t.mean(0)) / s)[:, :, d]
    x = (a * b).sum((0, 2)) / np.sqrt((a * a).sum((0, 2)) * (b * b).sum((0, 2)))
    return np.sign(x) * x * x


for tag, d in parts.items():
    print(f"{tag}, cosine                             " + " ".join(f"{k:4d}" for k in range(KM)))
    print("  decided by the sentence (training pairs)  " + line((c["cov"][:, d].sum(1) / c["raw"][:, d].sum(1))[:KM]))
    for n, p in S.items():
        print(f"  {n:26s} explained      " + line(r2(p, true, d)))
        print(f"  {'':26s} at best size   " + line(cor(p, true, d)))
    i, j = np.array(two).T
    print(f"  {'a second person':26s} at best size   " + line(cor(true[j], true[i], d)))
