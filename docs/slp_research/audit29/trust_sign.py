"""What is there to win by trusting the plan sign by sign? (CPU, validation; which signs are right comes from glosses, for diagnosis only)
Two motions of the same length, one made with the plan and one from the sentence alone, are joined at the borders of the signs that the network laid down:
  gate     the signs of the plan that the clip really has are taken from the motion with the plan, the others from the motion of the sentence
  reverse  the other way round           chance   as many signs from the sentence as in `gate`, drawn by lot (mean of three draws)
If `gate` is not clearly better than the plan alone and than `chance`, no gate on single signs can win much with these two behaviours.
usage: trust_sign.py <corpus> <pilot checkpoint> <plan motion.npz> <words motion.npz> [residual motion.npz]"""
import json
import sys

import kit
import numpy as np
import torch
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points
from plan_errors import lcs

from methods.accord_flow.infer import Generator
from methods.accord_flow.model import layout

torch.set_num_threads(10)
c, path, files = sys.argv[1], sys.argv[2], sys.argv[3:]
P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
O = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
va = kit.split(c)
o, b, h, ids = load(c, "GT")
ids = [int(i) for i in ids]
r = np.arange(len(ids))
Z = [np.load(f) for f in files]


def read(gen):
    """borders of the signs in frames, as the network lays them; nothing is generated"""
    out = {}
    for s in range(0, len(ids), 32):
        k = ids[s:s + 32]
        text, mask = gen.tok.encode_batch([va.inputs[i]["text"] for i in k], device="cpu")
        q = gen.book.batch([P[i] for i in k], None, "cpu")
        from methods.accord_flow.data import CORPORA
        R = gen.net.read(text, mask, torch.full((len(k),), CORPORA[c][1]), q["sign"], q["pieces"], q["item"])
        n = torch.tensor([round(len(Z[0][str(i)]) / 4) for i in k])
        a, e = layout(R["log_len"], q["item"], torch.arange(int(n.max()))[None] < n[:, None])
        for u, i in enumerate(k):
            m = int(q["item"][u].sum())
            out[i] = np.c_[a[u, :m], e[u, :m]] * 4
        print(s, end=" ", flush=True)
    print()
    return out


with torch.no_grad():
    span = read(Generator(path, "cpu"))
ok = {i: np.isin(np.arange(len(P[i])), list(lcs(O[i], P[i]))) for i in ids}  # the signs of the plan that the clip has, in order
print("signs", sum(map(len, ok.values())), "right", np.mean(np.concatenate(list(ok.values()))).round(3), "borders fit", np.mean([len(ok[i]) + 2 == len(span[i]) for i in ids]).round(3))
ok = {i: np.r_[True, ok[i], True] for i in ids}  # the network adds the rest pose at both ends of a plan


def weight(i, keep):
    """share of the first motion at every frame, over four frames at a border"""
    n = len(Z[0][str(i)])
    t, w = np.arange(n) + 0.5, np.zeros(n)
    for (a, e), k in zip(span[i], keep):
        if k:
            w += np.clip((t - a) / 4 + 0.5, 0, 1) * np.clip((e - t) / 4 + 0.5, 0, 1)
    return np.clip(w, 0, 1).astype(np.float32)[:, None, None]


def joints(z):
    J = sum(Parallel(4)(delayed(points)([z[str(i)] for i in ids[k:k + 40]]) for k in range(0, len(ids), 40)), [])
    return [q[0].astype(np.float32) for q in J], [q[1].astype(np.float32) for q in J]


def score(B, H):
    p = np.cumsum([0] + [len(q) for q in B])
    return body_hands(pairs(np.concatenate(B), np.concatenate(H), p, b, h, o, r, r))


J = [joints(z) for z in Z]
base = [score(*j) for j in J]
words = J[1]
for name, first, s0 in (("plan", J[0], base[0]),) + ((("residual", J[2], base[2]),) if len(J) > 2 else ()):
    print(f"{name:9s} alone {s0[:, 0].mean():.3f} {s0[:, 1].mean():.3f}      the sentence alone {base[1][:, 0].mean():.3f} {base[1][:, 1].mean():.3f}")
    lot = np.random.default_rng(0)
    for g, keeps in (("gate", [ok]), ("reverse", [{i: np.r_[True, ~ok[i][1:-1], True] for i in ids}]), ("chance", [{i: np.r_[True, lot.permutation(ok[i][1:-1]), True] for i in ids} for _ in range(3)])):
        s = np.mean([score(*zip(*[(w * first[0][u] + (1 - w) * words[0][u], w[:, None] * first[1][u] + (1 - w[:, None]) * words[1][u]) for u, i in enumerate(ids) for w in [weight(i, K[i])]])) for K in keeps], 0)
        d = s - s0
        e = 1.96 * d.std(0) / len(d) ** .5
        print(f"   {g:8s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}   to it {d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f}", flush=True)
