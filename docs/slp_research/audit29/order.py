"""Wrong signs or wrong order? ORACLE repair of one of the two in the plan in use (one GPU process, CSL validation, no training, own length of Residual kept).

in use      the plan of Residual
order       the same signs; those that the script has too are put into the order of the script, the others keep their places
signs       the signs of the script, those that the plan has too in the order of the plan
script      both right
"""
import json
import sys
from collections import Counter

import kit
import numpy as np
from fast import body_hands, pairs
from gpu_points import joints
from kin import load

from methods.articulator_flow.infer import Generator


def follow(plan, order):
    """the entries of `plan` that `order` has too, one to one, are put into the order of `order`"""
    left = Counter(plan) & Counter(order)
    want, need = [], Counter(left)
    for g in order:
        if need[g]:
            need[g] -= 1
            want.append(g)
    out, need = [], Counter(left)
    for g in plan:
        if need[g]:
            need[g] -= 1
            out.append(want.pop(0))
        else:
            out.append(g)
    return out


va = kit.split("csl")
own, script = (json.load(open(f"outputs/caf_improve/plans/csl{k}.json"))["val"] for k in ("", "_oracle"))
old = np.load("outputs/caf_improve/pred/csl_own_residual.npz")
frames = [len(old[str(i)]) for i in range(len(own))]
g = Generator("outputs/caf_improve/ckpt/csl/residual.pt", "cuda")
o, b, h, ids = load("csl", "GT")
P = {"in use": own, "order": [follow(p, s) for p, s in zip(own, script)], "signs": [follow(s, p) for p, s in zip(own, script)], "script": script}
moved = np.array([p != q for p, q in zip(own, P["order"])])
print(f"{100 * moved.mean():.1f} % of the plans have shared signs in another order", flush=True)
base = None
for k, plans in P.items():
    Q = g(va.inputs, plans, frames=frames)
    off = np.cumsum([0] + [len(q) for q in Q])
    x, y = joints(np.concatenate(Q))
    s = body_hands(pairs(x, y, off, b, h, o, np.arange(len(Q)), np.arange(len(Q))))
    base = s if base is None else base
    d = s - base
    e = 1.96 * d.std(0) / np.sqrt(len(d))
    print(f"   {k:8s} Body {s[:, 0].mean():.3f} ({d[:, 0].mean():+.3f}+-{e[0]:.3f})  Hands {s[:, 1].mean():.3f} ({d[:, 1].mean():+.3f}+-{e[1]:.3f}) | plans with another order: {d[moved].mean(0).round(3)}", flush=True)
