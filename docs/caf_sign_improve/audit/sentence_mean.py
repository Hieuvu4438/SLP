"""How low could DTW-JPE go for somebody who knows how a sentence is signed? CSL-Daily training clips. (CPU)

A sentence was signed by several people. The clip of one of them is the reference; the prediction is the clip of another one, or the
mean of 2, 3 ... others after their movements have been laid on the time line of the first (DTW over all joints). The error of a mean
of K is about sqrt(a + b / K): a = what is the reference's own, so K -> infinity is the best a predictor without noise can reach.
Clips keep their natural length (that of the first of the others).            usage: sentence_mean.py [targets=300] [least=4]
"""

import sys
from collections import defaultdict

import kit
import numpy as np
import torch
from common import split

from slp.evaluation.metrics import dtw_path

k = dict(a.split("=") for a in sys.argv[1:])
many, least = int(k.get("targets", 300)), int(k.get("least", 4))
torch.set_num_threads(4)
tr, fk = split("csl", "train"), kit.fk_model()
home = defaultdict(list)
for i, x in enumerate(tr.inputs):
    home[x["text"]].append(i)
print("clips per sentence", np.bincount([len(q) for q in home.values()]).tolist(), flush=True)
pool, rng = [q for q in home.values() if len(q) >= least], np.random.default_rng(0)
real, guess = [], defaultdict(list)


def joints(x):
    body, hands = kit.joints(fk, torch.from_numpy(x).to(kit.DEV))
    return np.concatenate((body.cpu().numpy().reshape(len(x), -1), hands.cpu().numpy().reshape(len(x), -1)), 1)


def laid(b, a, jb, ja):
    """clip b on the time line of clip a: the mean of the frames that the path joins to every frame"""
    cost = np.sqrt(((ja[:, None] - jb[None]) ** 2).reshape(len(ja), len(jb), -1, 3).sum(-1)).mean(-1)
    p, q = dtw_path(cost)
    out, n = np.zeros_like(a), np.bincount(p, minlength=len(a))
    np.add.at(out, p, b[q])
    return out / n[:, None]


for s in rng.choice(len(pool), many, replace=len(pool) < many):
    ids = rng.permutation(pool[s])[: least].tolist()
    x = [np.asarray(tr.targets[i], np.float32) for i in ids]
    j = [joints(v) for v in x]
    real.append(x[0])
    stack = [x[1]]
    guess[1].append(x[1])
    for n in range(2, least):
        stack.append(laid(x[n], x[1], j[n], j[1]))
        guess[n].append(np.mean(stack, 0).astype(np.float32))
e = {}
for n, p in guess.items():
    with torch.no_grad():
        body, hand = kit.dtw(fk, p, real)
    e[n] = np.mean(body), np.mean(hand)
    print(f"mean of {n} other people: Body {e[n][0]:.3f}  Hand {e[n][1]:.3f}  length {sum(map(len, p)) / sum(map(len, real)):.3f}", flush=True)
K = np.array(list(e))
for part, name in enumerate(("Body", "Hand")):
    b, a = np.polyfit(1 / K, np.array([v[part] for v in e.values()]) ** 2, 1)
    print(f"{name}: error^2 = {a:.2f} + {b:.2f} / K -> {np.sqrt(max(a, 0)):.2f} for infinitely many people")
