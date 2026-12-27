"""Hand shapes are decided frame by frame: the likeliest of 64. Then frequent shapes are chosen too often. What if the choice must
keep the shares that the shapes have in real signing? max sum log p(chosen) subject to those shares: one price per shape (the dual of
an optimal transport between frames and shapes), found on the predictions, and argmax(log p - strength * price).
(stored networks of plan_render_refine) usage: shape_law.py <corpus> <strength> ...      renderings are kept in /dev/shm"""

import json
import logging
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from compact_hold_core import held
from redecode import config, newest

from methods.plan_render_refine.renderer import export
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
order, f = np.argsort(frames), out / f"raw_{c}.pt"
if not f.exists():
    keep = []
    with torch.no_grad():
        for s in range(0, len(order), hp["batch"]):
            ids = order[s : s + hp["batch"]]
            n = torch.tensor([frames[i] for i in ids], device=m.dev)
            who = [(torch.full((len(ids),), k, device=m.dev), w) for k, w in m._styles(hp["signer"])]
            x, gone, line, _, score = m._render([m.renderer, *m.more], [own[i] for i in ids], [texts[i] for i in ids], n, who, hp)
            keep.append((x.float().cpu(), gone.float().cpu(), line[3].cpu(), score.half().cpu()))
    torch.save(keep, f)
keep = torch.load(f)
seen = [mask[..., None] & (gone < 0.5) for _, gone, mask, _ in keep]
# shares of the shapes in the training clips
g = out / f"shares_{c}.pt"
if not g.exists():
    tr = kit.split(c, "train")
    x = torch.from_numpy(np.concatenate([np.asarray(tr.targets[i], np.float32)[::4] for i in range(len(tr))]))
    ok = m.unnormalise(x)[:, 30:120].reshape(-1, 2, 45).abs().amax(-1) >= 1e-5
    k = m.shapes.classes(x)
    torch.save(torch.stack([torch.bincount(k[ok[:, s], s], minlength=m.shapes.k) / ok[:, s].sum() for s in (0, 1)]), g)
real = torch.load(g)


def prices(side):
    p = torch.cat([q[..., side, :][w[..., side]] for (*_, q), w in zip(keep, seen)]).float()
    price, r = torch.zeros(p.shape[1]), real[side].clamp_min(1e-4)
    for it in range(400):
        h = torch.bincount((p - price).argmax(-1), minlength=len(r)) / len(p)
        price += 0.5 / (1 + it / 40) * ((h + 1e-4) / (r + 1e-4)).log()
    first = torch.bincount(p.argmax(-1), minlength=len(r)) / len(p)
    print(["left", "right"][side], "shares off by", round(float((first - real[side]).abs().sum() / 2), 3), "before,", round(float((h - real[side]).abs().sum() / 2), 3), "after; prices", round(float(price.min()), 2), "to", round(float(price.max()), 2), flush=True)
    return price


P = torch.stack([prices(s) for s in (0, 1)])
for way in ways:
    y = [None] * len(texts)
    with torch.no_grad(), m._amp():
        for k, ((x, gone, mask, score), w) in enumerate(zip(keep, seen)):
            ids = order[k * hp["batch"] : (k + 1) * hp["batch"]]
            x = m._formed(x, score.float() - float(way) * P, w, hp)
            z = held(m.refiner, x, gone, mask, m.sigma, m.hparams["refiner"]["start"], hp["refine_steps"], torch.Generator(m.dev).manual_seed(k), 0.7)
            for i, v in zip(ids, export(z, gone, [frames[i] for i in ids], m.flat)):
                y[i] = v
    np.savez(f"outputs/caf_improve/pred/{c}_compact_law{way}.npz", **{str(i): v for i, v in enumerate(y)})
    S(f"compact_law{way}", y)
