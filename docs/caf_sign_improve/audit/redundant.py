"""Which parts of the finished network does it need? One part is switched off at inference, same lengths, same noise. (GPU, validation)

  all          as trained                      no noise     the start is the prototypes themselves
  no state     every step reads the prototypes instead of the state of the flow; only the 3D body is handed on
  no body      no 3D feedback                  one clock    all tokens settle together, not every fourth first
  1, 2, 3      so many steps                   bare         the prototypes without the network
  trunk, arms, hands + "as laid out"           this part of the result is that of the prototypes: does the network better it?
usage: redundant.py <corpus> <run> [clips]     -> outputs/caf_improve/redundant.jsonl
The network was trained with all parts: a loss here is an upper bound of what a part gives, and no loss means "train without it next".
"""

import json
import sys

import kit
import numpy as np
import torch
from common import load, split

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.language import STAGGERED_SCHEDULE_6, token_scale_ids

c, run = sys.argv[1:3]
many = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", kit.DEV)
assert g.residual
va, free = split(c), load(f"{c}_free")
ids = np.sort(np.random.default_rng(0).permutation(len(va.inputs))[:many]).tolist()
plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
inputs, plans, frames = [va.inputs[i] for i in ids], [plans[i] for i in ids], [len(free[i]) for i in ids]
S, mode, first = kit.Scorer(c, sub=ids), "all", None
PARTS = dict(trunk=slice(0, 32), arms=slice(32, 64), hands=slice(64, 128))
ROWS = {"1": (0, 6), "2": (0, 3, 6), "3": (0, 2, 4, 6)}


def rollout(text, text_mask, lang, tok, noise, anchor=None, feel=None, who=None, crowd=1, together=6, level=None, body=None, base=None):
    w, n = tok.float()[..., None], tok.shape[1]
    plan = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, token_scale_ids(n, tok.device).expand(len(tok), -1)]
    if mode == "one clock":
        plan = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device).mean(1)[:, None, None].expand_as(plan)
    plan = plan[list(ROWS.get(mode, range(7)))]
    y = (base if mode == "no noise" else noise.float()) * w
    for k in range(len(plan) - 1):
        t, u = plan[k], plan[k + 1]
        x1 = g.net.flow(text, text_mask, lang, y, t, tok, anchor, body, who, level, base)
        if k == len(plan) - 2:
            for part, s in PARTS.items():
                if mode == f"{part} as laid out":
                    x1[..., s] = base[..., s].to(x1.dtype)
            return x1 * w
        body = None if mode == "no body" else feel(x1, tok)
        y = base * w if mode == "no state" else (y + (u - t)[..., None] * (x1 - y) / (1 - t).clamp_min(1e-4)[..., None]) * w


g.net.rollout = rollout
for mode in ("all", "no noise", "no state", "no body", "one clock", "1", "2", "3", "bare", *(f"{q} as laid out" for q in PARTS)):
    p = g(inputs, plans, frames=frames, bare=mode == "bare")
    r = S(f"{run}: {mode}", p)
    first = first or (p, S.last)
    d, ci = {k: np.asarray(S.last[k], float) - np.asarray(first[1][k], float) for k in S.last}, {}
    for k, v in d.items():
        i = np.random.default_rng(0).integers(len(v), size=(2000, len(v)))
        s = v[i].mean(1) if k in ("body", "hand") else 100 * v[i].sum(1) / np.maximum(S.n[i].sum(1), 1)
        ci[k] = [round(float(q), 3) for q in (v.mean() if k in ("body", "hand") else 100 * v.sum() / max(S.n.sum(), 1), *np.percentile(s, [2.5, 97.5]))]
    row = dict(corpus=c, run=run, mode=mode, clips=len(ids), **{k: round(float(r[k]), 4) for k in r if k not in ("corpus", "name")}, against_all=ci)
    print("  against all:", ci, flush=True)
    with open("outputs/caf_improve/redundant.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    if c == "how2sign":
        np.savez(f"outputs/caf_improve/pred/{c}_{run}_off_{mode.replace(' ', '_')}.npz", **{str(i): x for i, x in zip(ids, p)})
