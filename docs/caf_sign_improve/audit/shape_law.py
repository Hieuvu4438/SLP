"""Hand shapes are decided frame by frame: the likeliest of 64. Then frequent shapes are chosen too often. What if the choice must
keep the shares that the shapes have in real signing? max sum log p(chosen) subject to those shares: one price per shape (the dual of
an optimal transport between frames and shapes), found on the predictions, and argmax(log p - strength * price). With "p" before the
strength the price is taken off the probability itself: this choice is right most often among all with these shares.
"cut": a hand is out of sight above a threshold per hand, chosen so that this is as frequent as in the training clips (else 0.2).
(stored networks of plan_render_refine) usage: shape_law.py <corpus> [cut] [p]<strength> ...      renderings are kept in /dev/shm"""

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

c, *ways = [a for a in sys.argv[1:] if a != "cut"]
law = "cut" in sys.argv
run, out = newest(f"prr_final_{c}"), Path("/dev/shm/compact_oracle")
out.mkdir(exist_ok=True)
m = get_method("plan_render_refine")(config(run), RunContext(out, 0, logging.getLogger("compact")))
m.load(run / "checkpoints")
va, S, hp = kit.split(c), kit.Scorer(c), m.hparams["decode"]
rows = {r["name"]: r for r in json.loads((run / "plans.json").read_text())}
own = [(rows[x["name"]]["signs"], rows[x["name"]]["p"]) for x in va.inputs]
texts, frames = [x["text"] for x in va.inputs], [rows[x["name"]]["frames"] for x in va.inputs]
order, f = np.argsort(frames), out / f"raw_{c}{'_cut' * law}.pt"


def render(hp):
    keep = []
    with torch.no_grad():
        for s in range(0, len(order), hp["batch"]):
            ids = order[s : s + hp["batch"]]
            n = torch.tensor([frames[i] for i in ids], device=m.dev)
            who = [(torch.full((len(ids),), k, device=m.dev), w) for k, w in m._styles(hp["signer"])]
            x, gone, line, _, score = m._render([m.renderer, *m.more], [own[i] for i in ids], [texts[i] for i in ids], n, who, hp)
            keep.append((x.float().cpu(), gone.float().cpu(), line[3].cpu(), score.half().cpu()))
    return keep


# shares of hidden hands and of the shapes in the training clips
g = out / f"shares_{c}.pt"
h = out / f"hidden_{c}.pt"
if not g.exists() or not h.exists():
    tr = kit.split(c, "train")
    x = torch.from_numpy(np.concatenate([np.asarray(tr.targets[i], np.float32)[::4] for i in range(len(tr))]))
    ok = m.unnormalise(x)[:, 30:120].reshape(-1, 2, 45).abs().amax(-1) >= 1e-5
    torch.save(1 - ok.float().mean(0), h)
    if not g.exists():
        k = m.shapes.classes(x)
        torch.save(torch.stack([torch.bincount(k[ok[:, s], s], minlength=m.shapes.k) / ok[:, s].sum() for s in (0, 1)]), g)
real, hidden = torch.load(g), torch.load(h)
if not f.exists():
    if law:
        p = torch.cat([gone[mask] for _, gone, mask, _ in render(hp | dict(cut=None))])  # undecided: the probabilities
        cut = torch.stack([torch.quantile(p[torch.randperm(len(p))[: 10**6], s], 1 - hidden[s]) for s in (0, 1)])
        print("out of sight in training clips", hidden.tolist(), "| above 0.2", (p > 0.2).float().mean(0).tolist(), "| thresholds", cut.tolist(), flush=True)
        hp = hp | dict(cut=cut)
    torch.save(render(hp), f)
keep = torch.load(f)
seen = [mask[..., None] & (gone < 0.5) for _, gone, mask, _ in keep]

def prices(side, plain):
    p = torch.cat([q[..., side, :][w[..., side]] for (*_, q), w in zip(keep, seen)]).float()
    p = p.exp() if plain else p
    price, r, best = torch.zeros(p.shape[1]), real[side].clamp_min(1e-4), (9.0, None)
    for it in range(600):
        h = torch.bincount((p - price).argmax(-1), minlength=len(r)) / len(p)
        off = float((h - real[side]).abs().sum() / 2)
        best = (off, price.clone()) if off < best[0] else best
        price += (0.02 if plain else 0.5) / (1 + it / 40) * ((h + 1e-4) / (r + 1e-4)).log()
    first = torch.bincount(p.argmax(-1), minlength=len(r)) / len(p)
    likely = p if plain else p.exp()
    now = (p - best[1]).argmax(-1, keepdim=True)
    print(["left", "right"][side], "probability" if plain else "log", "| shares off by", round(float((first - real[side]).abs().sum() / 2), 3), "before,", round(best[0], 4),
          "after | mean probability of the choice", round(float(likely.max(-1).values.mean()), 4), "->", round(float(likely.gather(1, now).mean()), 4), flush=True)
    return best[1]


P = {plain: torch.stack([prices(s, plain) for s in (0, 1)]) for plain in {w.startswith("p") for w in ways}}
for way in ways:
    y = [None] * len(texts)
    with torch.no_grad(), m._amp():
        for k, ((x, gone, mask, score), w) in enumerate(zip(keep, seen)):
            ids = order[k * hp["batch"] : (k + 1) * hp["batch"]]
            q, plain = score.float(), way.startswith("p")
            x = m._formed(x, (q.exp() if plain else q) - float(way.lstrip("p")) * P[plain], w, hp)
            z = held(m.refiner, x, gone, mask, m.sigma, m.hparams["refiner"]["start"], hp["refine_steps"], torch.Generator(m.dev).manual_seed(k), 0.7)
            for i, v in zip(ids, export(z, gone, [frames[i] for i in ids], m.flat)):
                y[i] = v
    way = "cut" * law + way
    np.savez(f"outputs/caf_improve/pred/{c}_compact_law{way}.npz", **{str(i): v for i, v in enumerate(y)})
    S(f"compact_law{way}", y)
