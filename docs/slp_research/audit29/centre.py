"""Does Residual reach the common way of signing of a sentence that it has learned? CSL-Daily training clips; sentences signed by three people or more.
The target is one of them; the guesses are Residual with the plan of a planner that has not seen the sentence, Residual with the signs of another signer's clip,
another signer, and the mean of two others laid on one time line. Everything keeps its natural length. Rule: lab/aim/BRIEF.md.
(CPU, no training)       usage: centre.py [first=300]"""
import json
import sys
from collections import defaultdict

import kit
import numpy as np
import torch
from by_path import path
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import points as every

from methods.articulator_flow.infer import Generator

many = next((int(a[6:]) for a in sys.argv if a.startswith("first=")), 300)
f = json.load(open("outputs/caf_improve/plans/csl.json"))
tr = kit.split("csl", "train")
home = defaultdict(list)
for i, x in enumerate(tr.inputs):
    if f["train"].get(x["name"]) and x["text"] in f["unseen"]:
        home[x["text"]].append(i)
rng = np.random.default_rng(0)
pool = [q for q in home.values() if len(q) >= 3]
three = np.array([rng.permutation(pool[s])[:3] for s in rng.permutation(len(pool))[:many]])
real = [[np.asarray(tr.targets[i], np.float32) for i in three[:, k]] for k in range(3)]


def points(P):
    Q = sum(Parallel(8)(delayed(every)([np.asarray(p, np.float32) for p in P[k:k + 20]]) for k in range(0, len(P), 20)), [])
    return np.concatenate([b for b, _ in Q]).astype(np.float32), np.concatenate([h for _, h in Q]).astype(np.float32), np.cumsum([0] + [len(p) for p in P])


def laid(x, y, jx, jy):
    """x on the time line of y"""
    out, n = np.zeros_like(y), np.zeros(len(y))
    for a, b in path(jx, jy):
        out[b] += x[a]
        n[b] += 1
    return out / n[:, None]


J = [points(r) for r in real]
flat = [np.concatenate((b, h.reshape(len(h), -1, 3)), 1).astype(np.float64) for b, h, _ in J]
two = [((y + laid(x, y, flat[2][J[2][2][k]:J[2][2][k + 1]], flat[1][J[1][2][k]:J[1][2][k + 1]])) / 2).astype(np.float32) for k, (x, y) in enumerate(zip(real[2], real[1]))]
torch.set_num_threads(12)
g = Generator("outputs/caf_improve/ckpt/csl/residual.pt", "cpu")
ask = [tr.inputs[i] for i in three[:, 0]]
G = {"Residual, guessed plan": points(g(ask, [f["unseen"][x["text"]] for x in ask])),
     "Residual, signs of another": points(g(ask, [[w for w, *_ in f["train"][tr.inputs[i]["name"]]] for i in three[:, 1]])),
     "another signer": J[1], "mean of two others": points(two)}
print(f"{len(three)} sentences of {len(pool)}", flush=True)


def spread(z, o):
    return np.sqrt(np.mean([((z[a:b] - z[a:b].mean(0)) ** 2).sum(-1).mean() for a, b in zip(o[:-1], o[1:])]))


def score(b, h, o):
    k = np.arange(len(o) - 1)
    return body_hands(pairs(b, h, o, *J[0], k, k))


def sized(z, o, w):
    return np.concatenate([(z[a:b] - z[a:b].mean(0)) * w + z[a:b].mean(0) for a, b in zip(o[:-1], o[1:])]).astype(np.float32)


b0, h0, o0 = G["Residual, guessed plan"]
sb, sh = spread(b0, o0), spread(h0, o0)
S, E = {}, {}
for n, (b, h, o) in G.items():
    S[n], E[n] = score(b, h, o), score(sized(b, o, sb / spread(b, o)), sized(h, o, sh / spread(h, o)), o)
    print(f"  {n:28s} Body {S[n][:, 0].mean():.3f}  Hands {S[n][:, 1].mean():.3f}   same amplitude {E[n][:, 0].mean():.3f} {E[n][:, 1].mean():.3f}   length {o[-1] / J[0][2][-1]:.3f}"
          f"   amplitude {spread(b, o) / spread(J[0][0], J[0][2]):.2f} {spread(h, o) / spread(J[0][1], J[0][2]):.2f}", flush=True)
for n in list(G)[:2]:
    for tag, Q in (("as they are", S), ("same amplitude", E)):
        d = Q[n] - Q["mean of two others"]
        e = 1.96 * d.std(0) / len(d) ** .5
        print(f"  {n} - mean of two others, {tag:15s} Body {d[:, 0].mean():+.3f}+-{e[0]:.3f}  Hands {d[:, 1].mean():+.3f}+-{e[1]:.3f}", flush=True)
