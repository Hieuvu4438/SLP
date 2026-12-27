"""Score checkpoints of the sign-anchored model on validation, with the clip lengths of V23, the same for all, or with those that the
network tells itself ("ownlength", as in the final evaluation).

usage: score.py <corpus> <run> [plan: own | shuffled | oracle | glossplan | core = signs and the ways between them, see core_plans.py | crowd<P> = mean of P signers | crowd<P>x<K> = in the first K steps only | bare = the prototypes without the flow]   -> outputs/caf_improve/pred, scores in outputs/slp_redesign/scores.jsonl
"""

import json
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from common import load, split

from methods.articulator_flow.infer import Generator

bands = [a[5:].split(",") for a in sys.argv[1:] if a.startswith("slow=")]  # networks with a transport: borders in Hz of trunk + arms/fingers/face, "1/1/0,0.5/0.5/0h,x"; h = the slow part of trunk and arms is held on the whole way; x = the estimate itself; default: as stored
ask = [a[5:] for a in sys.argv[1:] if a.startswith("sure=")]  # how clear the signs should be, for networks that know evidence: 3 | usual | least2 | none
c, run, kind = ([a for a in sys.argv[1:] if not a.startswith(("sure=", "slow=")) and a not in ("calm", "ownlength")] + ["own"])[:3]
va = split(c)
free = load(f"{c}_free")
path = Path(f"outputs/caf_improve/ckpt/{c}/{run}.pt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
g = Generator(path, dev) if path.exists() else Generator(f"outputs/caf_improve/ckpt/all/{run}.pt", dev, corpus=c)  # a network of all corpora
plans, who = None, {}
if kind.startswith("crowd"):  # "crowd9bare": the mean draft of nine signers, without the flow
    who = dict(zip(("crowd", "together"), map(int, kind[5:].removesuffix("bare").split("x"))))
if kind.endswith("bare") or kind == "forms":
    who["bare"] = True
if kind == "forms":  # the forms of the signs on the time line, before the language model makes a draft of them
    g.net.draft = lambda *q: (None, q[-1])
if g.planned:
    plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    if kind in ("oracle", "glossplan", "core"):  # the true signs, or those of a planner that learned from glosses, in the names of the network, see oracle_plan.py; diagnosis only
        plans = json.load(open(f"outputs/caf_improve/plans/{c}_{kind}.json"))["val"]
    if kind == "shuffled":  # the plan of another sentence: what does the text alone still carry?
        plans = [plans[i] for i in np.random.default_rng(0).permutation(len(plans))]
if ask and ask[0].startswith("signed"):  # "signed2": as clear as the sign is on average where it is signed at all, z > 2; a rare name leans on the mean of all names
    args = torch.load(path, map_location="cpu", weights_only=True)["args"]
    over, own = float(ask[0][6:] or 2), json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"]
    told = json.load(open(args["evidence"].format(corpus=c)))
    use = [(g.book.index.get(w, 0), z) for n, q in own.items() if told.get(n) for (w, *_), z in zip(q, told[n], strict=True) if z > over]
    at, z = (torch.tensor(v) for v in zip(*use))
    total, count = torch.zeros(len(g.book)).index_add_(0, at, z.float()), torch.bincount(at, minlength=len(g.book)).float()
    print(f"usual z {g.net.usual.mean():.2f}, where signed {z.float().mean():.2f}", flush=True)
    g.net.signed.copy_((total + 5 * z.float().mean()) / (count + 5))  # `usual` stays, since a calm trunk is asked for it
    who["sure"] = "signed"
elif ask:
    who["sure"] = None if ask[0] == "none" else ask[0] if ask[0].startswith(("usual", "least")) else float(ask[0])
if "calm" in sys.argv:
    who["calm"] = True
    ask[0] += "calm"
free = [len(free[i]) for i in range(len(va.inputs))]
name = f"anchor_{run}" + ("" if kind == "own" else f"_{kind}") + (f"_{ask[0]}" if ask else "") + ("_ownlength" if "ownlength" in sys.argv else "")
real, s = sum(map(len, va.targets)), kit.Scorer(c)
for band in bands[0] if bands else [None]:
    how = {} if band is None else dict(carried=False) if band == "x" else dict(slow=tuple(map(float, band.rstrip("h").split("/"))), hold=band.endswith("h"))
    p = g(va.inputs, plans, frames=None if "ownlength" in sys.argv else free, **who, **how)
    this = name + ("" if band is None else "_estimate" if band == "x" else f"_b{band.replace('/', '-')}")
    print(f"total length against the real clips {sum(map(len, p)) / real:.3f} (V23 {sum(free) / real:.3f})", flush=True)
    np.savez(f"outputs/caf_improve/pred/{c}_{this}.npz", **{str(i): x for i, x in enumerate(p)})
    s(this, p)
    np.savez(f"outputs/caf_improve/pred/{c}_{this}_clips.npz", n=s.n, **s.last)
