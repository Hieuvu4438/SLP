"""What do the six steps of the flow hand on to each other? Cut one channel at a time (validation, no training).

A step gets two things from the step before: the state y of the flow, and the 3D body read off its last estimate.
  all        as trained            no state   y is fresh noise at every step (the body is still handed on)
  no body    3D feedback off       nothing    both cut
  still      the state is handed on, but the clean estimate in it is that of ANOTHER sentence (does the network copy or correct?)
usage: memory.py <corpus> <run> [clips]
"""

import json
import sys

import kit
import numpy as np
import torch
from common import load, split

from methods.chereme_anchor_flow.flow_llm import STAGGERED_SCHEDULE_6, sample_smooth_gp_noise, token_scale_ids
from methods.articulator_flow.infer import Generator

c, run, n = sys.argv[1], sys.argv[2], int((sys.argv[3:] + ["150"])[0])
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", kit.DEV)
va, free = split(c), load(f"{c}_free")
ids = np.random.default_rng(0).permutation(len(va.inputs))[:n].tolist()
inputs, plans = [va.inputs[i] for i in ids], json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
plans = [plans[i] for i in ids]
gt, gloss = [np.asarray(va.targets[i], np.float32) for i in ids], [va.inputs[i]["gloss"].split() for i in ids]
judge, total, mode = kit.Judge(c), sum(map(len, gloss)), "all"


def rollout(text, text_mask, lang, tok, noise, anchor=None, feel=None, who=None, crowd=1, together=6, level=None, body=None, base=None):
    f, w = g.net, tok.float()[..., None]
    plan = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, token_scale_ids(tok.shape[1], tok.device).expand(len(tok), -1)]
    y = noise.float() * w
    for k in range(len(plan) - 1):
        t, u = plan[k], plan[k + 1]
        x1 = f.flow(text, text_mask, lang, y, t, tok, anchor, body, who, level, base)
        if k == len(plan) - 2:
            return x1 * w
        body = feel(x1, tok) if mode not in ("no body", "nothing") else None
        if mode in ("no state", "nothing"):
            y = sample_smooth_gp_noise(y.shape, device=y.device, ell=f.gp_ell) * w
        else:
            z = x1.roll(1, 0) if mode == "still" else x1
            y = (y + (u - t)[..., None] * (z - y) / (1 - t).clamp_min(1e-4)[..., None]) * w
    return y


g.net.rollout = rollout
base = None
for mode in ("all", "no state", "no body", "nothing", "still"):
    p = g(inputs, plans, frames=[len(free[i]) for i in ids], batch=16)
    base = base or p
    b, h = kit.dtw(g.fk, p, gt)
    d = np.mean([np.abs(x - y).mean() for x, y in zip(p, base)])
    s = " / ".join(f"{100 * v.sum() / total:.1f}" for v in judge(g.fk, p, gloss).values())
    print(f"{c} {run} {mode:9s} Body {b.mean():.3f}  Hand {h.mean():.3f}  signs {s}  change of the pose {d:.4f}", flush=True)
