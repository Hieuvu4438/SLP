"""Is there anything to forget? Cost of the frozen Residual on clips it has learned from and on validation, under the same conditions
(one GPU process, no training). Both get the true clip length and the time line that the network tells, both the plan that is made from the
sentence by planners which have not seen it (`unseen` for training sentences, the plan in use on validation).
Clips are matched by length: for every validation clip a training clip of the same length +- 3 %, without repetition.
usage: train_gap.py <corpus> [first=<n>] [prototypes of a training clip hold the clip itself: a small advantage of the training side]
"""
import json
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from gpu_points import joints

from methods.articulator_flow.infer import Generator

c = sys.argv[1]
few = next((int(a[6:]) for a in sys.argv if a.startswith("first=")), 600)
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
va, tr = kit.split(c), kit.split(c, "train")
nv, nt = np.array([len(x) for x in va.targets]), np.array([len(x) for x in tr.targets])
rng = np.random.default_rng(0)
plan_t = [f["unseen"].get(x["text"]) or [w for w, *_ in f["train"].get(x["name"]) or []] for x in tr.inputs]
told = np.mean([x["text"] in f["unseen"] for x in tr.inputs])
free = {int(i) for i in np.flatnonzero((nt >= 40) & (nt <= 400)) if plan_t[i]}
V, T = [], []
for i in rng.permutation(np.flatnonzero((nv >= 40) & (nv <= 400) & np.array([bool(p) for p in f["val"]]))):
    near = [j for j in np.flatnonzero(np.abs(nt - nv[i]) <= 0.03 * nv[i]) if int(j) in free]
    if near:
        j = int(rng.choice(near)); free.discard(j); V.append(int(i)); T.append(j)
    if len(V) == few:
        break
g = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", "cuda")
print(f"{c}: {len(V)} pairs of clips, mean length {nv[V].mean():.1f} / {nt[T].mean():.1f}; training plans from planners that have not seen the sentence: {100 * told:.0f} %", flush=True)


def cost(inputs, plans, targets):
    n = [4 * round(len(x) / 4) for x in targets]
    P = g(inputs, plans, frames=n)
    x, y = joints(np.concatenate(P)); a, b = joints(np.concatenate([np.asarray(t, np.float32) for t in targets]))
    k = np.arange(len(P))
    return body_hands(pairs(x, y, np.cumsum([0] + [len(p) for p in P]), a, b, np.cumsum([0] + [len(t) for t in targets]), k, k))


S = {"validation": cost([va.inputs[i] for i in V], [f["val"][i] for i in V], [va.targets[i] for i in V]),
     "training": cost([tr.inputs[i] for i in T], [plan_t[i] for i in T], [tr.targets[i] for i in T])}
other = np.roll(np.argsort(nt[T]), 1)[np.argsort(np.argsort(nt[T]))]  # the sentence of the clip next in length
S["training, other sentence"] = cost([tr.inputs[T[j]] for j in other], [plan_t[T[j]] for j in other], [tr.targets[i] for i in T])
other = np.roll(np.argsort(nv[V]), 1)[np.argsort(np.argsort(nv[V]))]
S["validation, other sentence"] = cost([va.inputs[V[j]] for j in other], [f["val"][V[j]] for j in other], [va.targets[i] for i in V])
for k, s in S.items():
    e = 1.96 * s.std(0) / np.sqrt(len(s))
    print(f"   {k:28s} Body {s[:, 0].mean():.3f}+-{e[0]:.3f}  Hands {s[:, 1].mean():.3f}+-{e[1]:.3f}", flush=True)
d = S["training"] - S["validation"]
e = 1.96 * d.std(0) / np.sqrt(len(d))
print(f"   training - validation        Body {d[:, 0].mean():+.3f}+-{e[0]:.3f}  Hands {d[:, 1].mean():+.3f}+-{e[1]:.3f}", flush=True)
