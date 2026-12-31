"""The ceiling of trust in single signs, inside the flow. (one GPU process, validation, no training; which signs are right comes from glosses, for diagnosis only)
trust_sign.py joins two finished motions. Here the network itself signs with some signs hidden: such a sign gives no name and no prototype, and its
tokens start from noise. It needs a network that has learned both ways of signing. Lengths are those of Residual.
  all shown | all hidden | the wrong ones hidden | the right ones hidden | as many hidden by lot
usage: trust_flow.py <corpus> <checkpoint> [first=<n>]"""
import json
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from gpu_points import joints
from kin import load
from plan_errors import lcs

from methods.hidden_plan_flow.infer import Generator

c, path = sys.argv[1:3]
opt = dict(q.split("=") for q in sys.argv[3:])
va = kit.split(c)
own = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
clips = list(range(len(va.inputs)))[: int(opt.get("first", 10**9))]
K, r = np.array([at[i] for i in clips]), np.arange(len(clips))
P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
O = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
wrong = [~np.isin(np.arange(len(P[i])), list(lcs(O[i], P[i]))) for i in clips]
lot = np.random.default_rng(0)
n = [len(own[str(i)]) for i in clips]
g = Generator(path, "cuda")
first = None
for name, hide in (("all shown", None), ("all hidden", "all"), ("wrong hidden", wrong), ("right hidden", [~q for q in wrong]), ("by lot", [lot.permutation(q) for q in wrong])):
    X = g([va.inputs[i] for i in clips], [P[i] for i in clips], frames=n, hide=hide)
    q = np.cumsum([0] + [len(z) for z in X])
    s = body_hands(pairs(*joints(np.concatenate(X)), q, b, h, o, r, K))
    first = s if first is None else first
    d = s - first
    e = 1.96 * d.std(0) / len(d) ** .5
    print(f"{name:13s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}   to all shown {d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f}", flush=True)
print("finished")
