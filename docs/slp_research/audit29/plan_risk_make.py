"""Does the plan matter in the space of motions? Step 1: the frozen Residual signs many plans of one sentence. (one GPU process, CSL validation, no training)

The plans are the stored draws of the five gloss-free planners (outputs/slp_redesign/plan/csl_prr_main_csl_risk.json); text only. All motions of a
sentence get the SAME length, the one that Residual tells for the plan in use, so no choice between them can win by length.
usage: plan_risk_make.py <draws> [first=<n>]   -> /dev/shm/review29/plan_risk.npz + .json
"""
import json
import sys
import time

import kit
import numpy as np
import torch

from methods.articulator_flow.infer import Generator

K = int(sys.argv[1])
few = next((int(a[6:]) for a in sys.argv if a.startswith("first=")), 10**9)
va = kit.split("csl")
r = json.load(open("outputs/slp_redesign/plan/csl_prr_main_csl_risk.json"))
use = dict(zip([x["text"] for x in va.inputs], json.load(open("outputs/caf_improve/plans/csl.json"))["val"]))
own = np.load("outputs/caf_improve/pred/csl_own_residual.npz")
length = {x["text"]: len(own[str(i)]) for i, x in enumerate(va.inputs)}
item = {x["text"]: x for x in va.inputs}
rows, inputs, plans, frames = [], [], [], []
for t, q in list(zip(r["texts"], r["drawn"]))[:few]:
    count = {}
    for y in q[:K]:
        if y:
            count[tuple(y)] = count.get(tuple(y), 0) + 1
    for y, n in [(tuple(use[t]), 0), *count.items()]:
        rows.append((t, list(y), n))
        inputs.append(item[t])
        plans.append(list(y))
        frames.append(length[t])
print(len(rows), "motions of", len({a for a, *_ in rows}), "sentences", flush=True)
g, t0 = Generator("outputs/caf_improve/ckpt/csl/residual.pt", "cuda"), time.time()
P = g(inputs, plans, frames=frames)
print(f"{time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
np.savez("/dev/shm/review29/plan_risk.npz", off=np.cumsum([0] + [len(p) for p in P]), x=np.concatenate(P).astype(np.float32))
json.dump(rows, open("/dev/shm/review29/plan_risk.json", "w"), ensure_ascii=False)
