"""On what does a network lean: the sentence or the sign plan? (one GPU process, validation, no training; glosses only in the oracle plan, for diagnosis)
The networks of Residual and of pilots of accord_flow or hidden_plan_flow (reading the whole plan) draw the same clips with the same lengths under conditions that are wrong or right:
  own     sentence and plan as at inference            true    the plan of the annotators' glosses, the sentence as it is
  astray  the plan of another sentence                 mute    the sentence of another clip, with the plan of the right one
  words   nothing of the plan (pilots only)
usage: lean.py <corpus> <pilot checkpoint>[,<another>] [first=<n>] [device=cpu threads=<n>] [save=<npz>]      `single:` before a checkpoint of the reported method's folder"""
import json
import sys

import kit
import numpy as np
from fast import body_hands, pairs
from kin import load, points

from methods.articulator_flow.infer import Generator as Single
from methods.crowd_path_flow.infer import Generator as Crowd
from methods.hidden_plan_flow.infer import Generator as Hidden
from methods.read_first_flow.infer import Generator as Read

c, path = sys.argv[1:3]
opt = dict(q.split("=") for q in sys.argv[3:])
dev = opt.get("device", "cuda")
if dev == "cuda":
    from gpu_points import joints
else:
    import torch
    torch.set_num_threads(int(opt.get("threads", 4)))
    joints = lambda P: tuple(np.concatenate(q).astype(np.float32) for q in zip(*points([P])))  # noqa: E731
va = kit.split(c)
own = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
clips = list(range(len(va.inputs)))[: int(opt.get("first", 10**9))]
K, r = np.array([at[i] for i in clips]), np.arange(len(clips))
plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
true = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
far = np.random.default_rng(0).permutation(len(clips))
far = [int(q) if va.inputs[int(q)]["text"] != va.inputs[i]["text"] else int(far[(i + 1) % len(far)]) for i, q in enumerate(far)]
X = [va.inputs[i] for i in clips]
CASE = dict(own=(X, [plans[i] for i in clips]), true=(X, [true[i] or [""] for i in clips]), astray=(X, [plans[clips[q]] for q in far]),
            mute=([x | {"text": va.inputs[clips[q]]["text"]} for x, q in zip(X, far)], [plans[i] for i in clips]))
n = [len(own[str(i)]) for i in clips]
S = {}
nets = [("Residual", Single, f"outputs/caf_improve/ckpt/{c}/residual.pt")] + [(f"pilot {k}", *((Single, q[7:]) if q.startswith("single:") else (Crowd, q) if "crowd" in q else (Read if "read_first_flow" in q else Hidden, q))) for k, q in enumerate(path.split(","), 1)]
for who, kind, file in nets:
    g = kind(file, dev)
    print(who, file)
    for k, (x, p) in (CASE | (dict(words=CASE["own"]) if kind not in (Single, Crowd) else {})).items():
        P = g(x, p, frames=n, **(dict(hide="all") if k == "words" else {}))
        q = np.cumsum([0] + [len(z) for z in P])
        S[who, k] = s = body_hands(pairs(*joints(np.concatenate(P)), q, b, h, o, r, K))
        d = s - S.get(("Residual", "own" if k == "words" else k), s)
        e = 1.96 * d.std(0) / len(d) ** .5
        f = s - S[who, "own"]
        print(f"{who:18s} {k:7s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}   to its own {f[:, 0].mean():+.3f} {f[:, 1].mean():+.3f}   to Residual {d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f}", flush=True)
if "save" in opt:    # sums of every clip, to compare two pilots with each other
    np.savez(opt["save"], **{f"{a}|{b}": q for (a, b), q in S.items()})
print("finished")
