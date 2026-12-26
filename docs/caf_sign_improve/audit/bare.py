"""What do the bare prototypes carry, on the time line of a network without prototypes? usage: bare.py <corpus> <run> [clips]"""

import json
import sys

import kit
import numpy as np
import torch
from common import load, split

from methods.articulator_flow.infer import ROOT, Generator
from methods.articulator_flow.prototypes import Uses

c, run, n = sys.argv[1], sys.argv[2], int((sys.argv[3:] + ["300"])[0])
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", kit.DEV)
train = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
U = Uses(train["y"], [f["train"][q] for q in train["names"]], g.book)
g.net.proto = U.mean().to(g.dev)
va, free, plans = split(c), load(f"{c}_free"), f["val"]
ids = np.random.default_rng(1).permutation(len(va.inputs))[:n].tolist()
gt, gloss = [np.asarray(va.targets[i], np.float32) for i in ids], [va.inputs[i]["gloss"].split() for i in ids]
judge, total = kit.Judge(c), sum(map(len, gloss))
print(c, "share of the plan's signs with a prototype:", round(float(np.mean([s in g.book.index for i in ids for s in plans[i]])), 3))
net = np.load(f"outputs/caf_improve/pred/{c}_anchor_{run}.npz")
for name, p in (("network", [net[str(i)] for i in ids]), ("bare", g([va.inputs[i] for i in ids], [plans[i] for i in ids], frames=[len(free[i]) for i in ids], bare=True))):
    b, h = kit.dtw(g.fk, p, gt)
    print(f"{c} {name:8s} Body {b.mean():.3f}  Hand {h.mean():.3f}  signs " + " / ".join(f"{100 * v.sum() / total:.1f}" for v in judge(g.fk, p, gloss).values()), flush=True)
