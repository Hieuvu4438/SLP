"""How long does it take to make the motion of a sentence? Wall clock per sentence at batch 1 and 32, with the number of parameters; the first
calls are not counted. (GPU, alone on the card, else the numbers say nothing)
usage: pace_of_use.py <corpus> <run> ...      runs as in outputs/caf_improve/ckpt/<corpus>"""

import json
import sys
import time

import torch
from common import load, split

from methods.articulator_flow.infer import Generator

c, *runs = sys.argv[1:]
va, free, plans = split(c), load(f"{c}_free"), json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
for r in runs:
    g = Generator(f"outputs/caf_improve/ckpt/{c}/{r}.pt")
    knows = getattr(g.net, "sure", None) is not None
    size = {n: sum(q.numel() for q in m.parameters()) / 1e6 for n, m in (("network", g.net), ("transport", g.carrier), ("codec", g.codec)) if m is not None}
    print(f"{c} {r}: " + ", ".join(f"{n} {v:.0f} M" for n, v in size.items()), flush=True)
    for batch, many in ((1, 40), (32, 256)):
        ids = list(range(many + batch))
        call = lambda q, **k: g([va.inputs[i] for i in q], [plans[i] for i in q], frames=[len(free[i]) for i in q], batch=batch, **(dict(sure="signed") if knows else {}), **k)  # noqa: B023, E731
        for name, how in (("all", {}), ("without the transport", dict(carried=False))) if g.carrier is not None else (("all", {}),):
            call(ids[:batch], **how)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            call(ids[batch:], **how)
            torch.cuda.synchronize()
            took, shown = time.perf_counter() - t0, sum(len(free[i]) for i in ids[batch:]) / 25
            print(f"   batch {batch:2d}, {name:22s} {1000 * took / many:7.1f} ms per sentence, {took / shown:.4f} s per second of motion", flush=True)
