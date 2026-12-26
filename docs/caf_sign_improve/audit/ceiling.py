"""What is lost by the plan and what by the motion? 300 TRAINING sentences with better and better plans.

usage: ceiling.py <corpus> <run>
  own plan + own borders    names and frames read off this very clip: only the motion generator can still be wrong
  own plan                  the network tells the durations
  unseen plan               as for a new sentence (CSL: plan of a planner that has not seen the sentence)
The generator has been trained on these sentences, so this is a ceiling, not a score.
"""

import json
import sys

import kit
import numpy as np
from common import load, split

from methods.articulator_flow.infer import Generator

c, run = sys.argv[1:3]
tr, t300 = split(c, "train"), load(f"{c}_train300")
ids = list(t300)
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
own = [f["train"][tr.inputs[i]["name"]] for i in ids]
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", *([] if __import__("torch").cuda.is_available() else ["cpu"]))
inputs, gt = [tr.inputs[i] for i in ids], [np.asarray(tr.targets[i], np.float32) for i in ids]
names, cut = [[q[0] for q in p] for p in own], [np.array([q[1:] for q in p]).reshape(-1, 2) for p in own]
P = {"reference": gt, "V23": [t300[i] for i in ids], "own plan + own borders": g(inputs, names, cut, frames=[len(x) for x in gt]), "own plan": g(inputs, names, frames=[len(t300[i]) for i in ids])}
if f["unseen"]:
    P["unseen plan"] = g(inputs, [f["unseen"].get(x["text"], []) for x in inputs], frames=[len(t300[i]) for i in ids])
fk = kit.fk_model()
judge, gloss = kit.Judge(c), [x["gloss"].split() for x in inputs]
n = sum(map(len, gloss))
for k, p in P.items():
    b, h = kit.dtw(fk, p, gt)
    print(f"{c} {run} {k:24s} signs " + " / ".join(f"{100 * v.sum() / n:.1f}" for v in judge(fk, p, gloss).values()) + f"  Body {b.mean():.3f}  Hand {h.mean():.3f}", flush=True)
