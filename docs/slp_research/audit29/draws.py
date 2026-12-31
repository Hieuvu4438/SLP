"""How far does the start noise alone move the motion of Residual, compared with another training seed? (CPU, validation; rule in lab/more/claude/brief.md)
usage: draws.py <corpus> <stored other seed> [clips]"""
import json
import sys

import kit
import numpy as np
import torch
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points

import methods.articulator_flow.infer as infer

c, other = sys.argv[1], sys.argv[2]
va = kit.split(c)
plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
use = list(range(len(va.inputs)))[: int(sys.argv[3]) if len(sys.argv) > 3 else None]
torch.set_num_threads(16)
g = infer.Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", "cpu")
usual = infer.stable_seed


def draw(k):
    infer.stable_seed = lambda key, *a: usual(key, 0, k)
    return g([va.inputs[i] for i in use], [plans[i] for i in use], batch=32)


def pack(xs):
    parts = [xs[k:k + 20] for k in range(0, len(xs), 20)]
    R = sum(Parallel(12)(delayed(points)(q) for q in parts), [])
    return np.cumsum([0] + [len(b) for b, _ in R]), np.concatenate([b for b, _ in R]), np.concatenate([h for _, h in R])


def stored(n):
    o, b, h, ids = load(c, n)
    return (o, b, h), {int(i): u for u, i in enumerate(ids)}


def dist(X, at, Y, to):
    J = [i for i in use if i in at and i in to]
    return body_hands(pairs(X[1], X[2], X[0], Y[1], Y[2], Y[0], np.array([at[i] for i in J]), np.array([to[i] for i in J])))


here = {i: u for u, i in enumerate(use)}
gt, gat = stored("GT")
s0, a0 = stored("caf:own_residual")
s1, a1 = stored(other)
D = []
for k in range(3):
    D.append(pack(draw(k)))
    d = dist(D[-1], here, gt, gat)
    print(f"{c} draw {k}: score {d[:, 0].mean():.3f} {d[:, 1].mean():.3f}   to the stored seed 0: {dist(D[-1], here, s0, a0).mean(0).round(3)}", flush=True)
seed = dist(s0, a0, s1, a1).mean(0)
print(f"between seeds {seed.round(3)}")
for a, b in ((0, 1), (0, 2), (1, 2)):
    d = dist(D[a], here, D[b], here).mean(0)
    print(f"between draws {a} {b}: {d.round(3)}   ratio {(d / seed).round(3)}")
