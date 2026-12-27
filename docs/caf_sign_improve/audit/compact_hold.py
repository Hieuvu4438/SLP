"""The transport of the compact renderer (plan_render_refine): slow part put back at the end, or held on the whole way? (stored networks)

usage: compact_hold.py <corpus> <way> ...     a way: split1 = as stored (1 Hz, hands that meet, faded ends) | hold<Hz>[m][f]
  m = where the wrists meet in the free transport (12 to 22 cm) the slow part of the arms is free, too      f = faded ends
The renderings are kept in /dev/shm, so that further ways cost only the transport.
"""

import json
import logging
import math
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from redecode import config, newest

from methods.plan_render_refine.refiner import ends, integrate, meeting
from methods.plan_render_refine.renderer import ARM, export, lowered, slower
from methods.plan_render_refine.transport import carry
from slp.registry import get_method
from slp.tracking.run import RunContext

c, *ways = sys.argv[1:]
run, out = newest(f"prr_final_{c}"), Path("/dev/shm/compact_oracle")
out.mkdir(exist_ok=True)
m = get_method("plan_render_refine")(config(run), RunContext(out, 0, logging.getLogger("compact")))
m.load(run / "checkpoints")
va, S, hp = kit.split(c), kit.Scorer(c), m.hparams["decode"]
rows = {r["name"]: r for r in json.loads((run / "plans.json").read_text())}
own = [(rows[x["name"]]["signs"], rows[x["name"]]["p"]) for x in va.inputs]
texts, frames = [x["text"] for x in va.inputs], [rows[x["name"]]["frames"] for x in va.inputs]
order, f = np.argsort(frames), out / f"rendered_{c}.pt"
if not f.exists():
    keep = []
    with torch.no_grad():
        for s in range(0, len(order), hp["batch"]):
            ids = order[s : s + hp["batch"]]
            n = torch.tensor([frames[i] for i in ids], device=m.dev)
            who = [(torch.full((len(ids),), k, device=m.dev), w) for k, w in m._styles(hp["signer"])]
            x, gone, line, _, score = m._render([m.renderer, *m.more], [own[i] for i in ids], [texts[i] for i in ids], n, who, hp)
            keep.append([v.float().cpu() for v in (m._formed(x, score, line[3][..., None] & (gone < 0.5), hp), gone)] + [line[3].cpu()])
    torch.save(keep, f)
keep = torch.load(f)


def held(net, base, gone, mask, sigma, start, steps, gen, hz, free=None):
    """as transport.carry, but after every step what is slower than `hz` in trunk and arms is that of the start again; free [B,T,1] = 1
    where it may go"""
    noise = start * sigma * torch.randn(base.shape, device=base.device, generator=gen)
    x, old, u = base + noise, None, slice(0, 30)
    ts = [(1 - math.cos(math.pi * i / steps)) / 2 for i in range(steps + 1)]
    lam = [math.log(t / (1 - t)) if 0 < t < 1 else math.inf for t in ts]
    rest = 1 if free is None else 1 - free

    def back(x, t):
        off = x[..., u] - base[..., u] - (1 - t) * noise[..., u]
        return torch.cat((x[..., u] - rest * slower(off, mask, hz), x[..., 30:]), -1)

    for i in range(steps):
        a, b = ts[i], ts[i + 1]
        now = net(x, gone, mask, torch.full((len(x),), a, device=x.device))
        if i == steps - 1:
            x = back(now, 1.0)
            break
        d = now + (now - old) * (lam[i + 1] - lam[i]) / (2 * (lam[i] - lam[i - 1])) if i > 1 else now
        x, old = back((1 - b) / (1 - a) * x + (b - a * (1 - b) / (1 - a)) * d, b), now
    for a, d in zip(ARM, lowered(gone, mask).unbind(-1)):
        x[..., a] = torch.lerp(x[..., a], base[..., a], d[..., None])
    return x


for way in ways:
    y, gen, start, steps = [None] * len(texts), torch.Generator(m.dev).manual_seed(0), m.hparams["refiner"]["start"], hp["refine_steps"]
    with torch.no_grad(), m._amp():
        for k, (x, gone, mask) in enumerate(keep):
            x, gone, mask, ids = x.to(m.dev), gone.to(m.dev), mask.to(m.dev), order[k * hp["batch"] : (k + 1) * hp["batch"]]
            if way == "split1":
                z = carry(m.refiner, x, gone, mask, m.sigma, start, steps, gen, (1, 0, 0), m._joints, hp["meet"], hp["fade"])
            else:
                free = None
                if "m" in way:
                    whole = carry(m.refiner, x, gone, mask, m.sigma, start, steps, torch.Generator(m.dev).manual_seed(k), (0, 0, 0))
                    free = meeting(m._joints, whole, mask, *hp["meet"])
                z = held(m.refiner, x, gone, mask, m.sigma, start, steps, torch.Generator(m.dev).manual_seed(k), float(way[4:].rstrip("mf")), free)
                if way.endswith("f"):
                    z = x + ends(mask, hp["fade"]).to(z) * (z - x)
            for i, v in zip(ids, export(z, gone, [frames[i] for i in ids], m.flat)):
                y[i] = v
    np.savez(f"outputs/caf_improve/pred/{c}_compact_{way}.npz", **{str(i): v for i, v in enumerate(y)})
    S(f"compact_{way}", y)
