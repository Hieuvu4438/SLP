"""The ceiling of a plan that knows where it has no name for a sign. (validation, no training; glosses for diagnosis only)
The plan of a sentence names some of the signs of the clip and leaves others out without a word. Here a network that has learned to sign with and
without the plan is given, at the lengths of Residual:
  own        the plan as predicted
  matched    only its right signs                                      -> what the wrong ones cost
  open       its right signs, and a blank where the clip has a sign that the plan misses: no name, no prototype, start from noise
  slots      blanks only, one for every sign of the clip               -> what the number of signs alone is worth
  true       the signs of the clip
A blank also hides its name from the pass that reads the plan. If `open` is not clearly better than `own`, knowing the gaps is worth nothing.
usage: open_plan.py <corpus> <checkpoint> [device=cuda] [first=<n>] [only=open,true]"""
import json
import sys

import kit
import numpy as np
import torch
from fast import body_hands, pairs
from kin import load, points
from plan_errors import lcs

from methods.hidden_plan_flow.infer import Generator

c, path = sys.argv[1:3]
opt = dict(q.split("=") for q in sys.argv[3:])
dev = opt.get("device", "cuda")
torch.set_num_threads(int(opt.get("threads", 4)))
va = kit.split(c)
stored = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
O = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
clips = np.random.default_rng(0).permutation([i for i in range(len(va.inputs)) if O[i]])[: int(opt.get("first", 10**9))].tolist()
clips.sort(key=lambda i: len(stored[str(i)]))  # little padding
K, r = np.array([at[i] for i in clips]), np.arange(len(clips))
n = [len(stored[str(i)]) for i in clips]


def case(k, i):
    """names ("" = blank) and which are hidden"""
    p, q = P[i], O[i]
    if k == "own":
        return p, [False] * len(p)
    if k == "true":
        return q, [False] * len(q)
    if k == "slots":
        return [""] * len(q), [True] * len(q)
    if k == "matched":
        keep = [p[j] for j in sorted(lcs(q, p))]
        return keep or [""], [False] * len(keep) or [True]
    hit = lcs(p, q)
    return [g if j in hit else "" for j, g in enumerate(q)], [j not in hit for j in range(len(q))]


g = Generator(path, dev)
first = None
for k in opt.get("only", "own,matched,open,slots,true").split(","):
    plans, hide = zip(*[case(k, i) for i in clips])
    X = g([va.inputs[i] for i in clips], list(plans), frames=n, hide=[np.array(q) for q in hide])
    p = np.cumsum([0] + [len(z) for z in X])
    if dev == "cuda":
        from gpu_points import joints
        B, H = joints(np.concatenate(X))
    else:
        B, H = (np.concatenate(q).astype(np.float32) for q in zip(*points(X)))
    s = body_hands(pairs(B, H, p, b, h, o, r, K))
    first = s if first is None else first
    d = s - first
    e = 1.96 * d.std(0) / len(d) ** .5
    print(f"{k:8s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}   to the first {d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f}   blanks {np.mean(np.concatenate(hide)):.2f}, {len(clips)} clips", flush=True)
print("finished")
