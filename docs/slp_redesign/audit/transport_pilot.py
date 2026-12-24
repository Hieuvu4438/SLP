"""A flow that carries the renderings to real motion instead of sampling motion for a sentence. (GPU pilot)

Posterior-mean rectified flow (PMRF, arXiv 2410.00418): start = rendering + little noise, end = the reference on the time line of
the rendering, and the network sees nothing but the present state: no sentence, no plan, no signer, not even the rendering itself.
A conditional flow draws a sample, whose squared error is twice that of the mean; this one learns the short way from the
distribution of renderings to that of real motion. In the Gaussian case it is the amplification that `lift` does with one number.

usage: transport_pilot.py <corpus> <experiment> <variant> [<variant> ...]
A variant is a comma-separated list of
  pairs=held|share|true|<n>  held-out renderings of two half-trained renderers (cache; mean of the signers, 2,000 steps each) |
                        the final renderer on its own training clips, mean of the signers, hand shapes decided as in use |
                        the same with the hand shapes of the reference: what was decided is right, detail is missing (needs
                        parts=fingers, or the arms are read off the fingers) |
                        as share, with the renderer of render_pilot.py after n steps, which knows its training clips less well
  parts=all|arms|fingers  whole pose | trunk, arms and face: the fingers are neither read nor changed (needed for pairs=held,
                        which show the hand shapes of the reference) | only the fingers are read and changed
  cond=1                the network also sees the rendering, as in a conditional flow
  s=<x>                 starting noise in units of the spread of the residual, the same in training and use
  window=<n>            every step of 2 frames sees n steps on both sides (0 = the whole clip)
  loss=square|robust    layers=<n>  width=<n>  steps=<n>
The output is stored for the whole way; rendering + way * (output - rendering) is the best trade between distance and realism
(Freirich et al. 2021, theorem 3) and needs no network: mix_ways.py.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from final import Natural, movement, moving
from flow_pilot import square_losses
from kit import DEV, ROOT, Scorer, fk_model, save, split
from torch import nn
from torch.nn import functional as F

from methods.plan_render_refine.clips import Clips, buckets
from methods.plan_render_refine.layers import Block, ema_update, time_features
from methods.plan_render_refine.refiner import integrate, refine_losses, rejoin, spread
from slp.registry import get_method
from slp.tracking.run import RunContext

TRY = os.environ.get("TRY", "")
PARTS = dict(all=[*range(133)], arms=[*range(30), *range(120, 133)], fingers=[*range(30, 120)])


class Transport(nn.Module):
    """motion [B,T,133] at time t of the flow -> clean motion; it sees where the hands are out of sight and nothing else"""

    def __init__(self, keep, d=384, layers=6, heads=6, window=16, drop=0.1, cond=False):
        super().__init__()
        self.window, self.keep, self.cond, k = window, keep, cond, len(keep)
        self.inp, self.down = nn.Conv1d(k * (1 + cond) + 2, d, 5, padding=2), nn.Conv1d(d, d, 4, 2, 1)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, cond=d, drop=drop) for _ in range(layers)])
        self.up, self.out = nn.ConvTranspose1d(d, d, 4, 2, 1), nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, k, 5, padding=2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, gone, mask, t, base):
        n, m, seen = x.shape[1], mask[:, None].float(), (1 - gone).repeat_interleave(45, -1)
        z = [torch.cat((v[..., :30], v[..., 30:120] * seen, v[..., 120:]), -1)[..., self.keep] for v in ((x, base) if self.cond else (x,))]
        z = torch.cat(z, -1)
        skip = F.gelu(self.inp(torch.cat((z, gone), -1).transpose(1, 2) * m)) * m
        y = self.down(skip).transpose(1, 2)
        half = (F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0)[:, : y.shape[1]]
        pos = torch.arange(y.shape[1], device=y.device)[None].expand(len(x), -1)
        see = half
        if self.window:
            see = half[:, None] & ((pos[:, :, None] - pos[:, None]).abs() <= self.window)
            see = see | torch.eye(y.shape[1], dtype=torch.bool, device=y.device)  # steps after the end see themselves
        c = self.time(time_features(t))
        for b in self.blocks:
            y = b(y, see, pos, c)
        d = self.out(self.up(y.transpose(1, 2))[..., :n] + skip).transpose(1, 2).float()
        return x.index_add(-1, torch.tensor(self.keep, device=x.device), d)


def held(m, run, c):
    """the cached pairs of the first pilot"""
    d = torch.load(ROOT / "cache" / f"{c}_pairs_heldout_true_shapes.pt", map_location="cpu", weights_only=False)
    p = Clips.__new__(Clips)
    p.device, p.joints, p.texts, p.len, p.vocab, p.shape = m.dev, m._joints, list(d["texts"]), np.asarray(d["len"]), m.vocab, None
    p.off = np.r_[0, np.cumsum(p.len)]
    p.x, p.ok, p.signer = d["x"].to(m.dev), d["ok"].to(m.dev), d["signer"].to(m.dev)
    p.more = {k: v.to(m.dev) for k, v in d["more"].items()}
    p.set_items(d["windows"], vocab=m.vocab)
    return p


def as_used(m, run, c, net):
    """the training clips as `net` shows them in use: mean of the signers, hand shapes decided"""
    plain, own = m._render, m.renderer

    def render(net, plans, texts, n, who, hp):
        x, gone, line, items, score = plain(net, plans, texts, n, who, hp)
        return m._formed(x, score, line[3][..., None] & (gone < 0.5), hp), gone, line, items, score

    m._render, m.renderer, m.hparams["refiner"]["own"] = render, net or own, 0.0
    p = m._renderings(*m._finished(split(c, "train"), run))
    m._render, m.renderer = plain, own
    return p


def right_shapes(m, run, c):
    """the renderer's training clips, mean of the signers, with the hand shapes of the reference as the decision"""
    m.hparams["refiner"]["own"] = 0.0
    p = m._renderings(*m._finished(split(c, "train"), run))
    k, share, base = m.shapes.classes(p.x), m.hparams["decode"]["shape"], p.more["base"]
    for a, b in zip(p.off[:-1], p.off[1:]):
        seen = p.ok[a:b] & (p.more["gone"][a:b] < 0.5)
        f = m.shapes.fingers(F.one_hot(k[a:b], m.shapes.k).float()[None], seen[None])[0]
        base[a:b, 30:120] = torch.lerp(base[a:b, 30:120], f, share * seen.float().repeat_interleave(45, -1))
    return p


def decoder(m, net, s, sigma, steps=25):
    """`_decode` with the transport after the decision for hand shapes"""

    def decode(plans, texts, frames, hp, gen):
        styles, n = m._styles(hp["signer"]), torch.tensor(frames, device=m.dev)
        who = [(torch.full((len(plans),), k, device=m.dev), w) for k, w in styles]
        base, gone, line, _, score = m._render(m.renderer, plans, texts, n, who, hp)
        mask, u = line[3], net.keep
        base = m._formed(base, score, mask[..., None] & (gone < 0.5), hp)
        x = base.clone()
        x[..., u] += (s * sigma * torch.randn(base.shape, device=base.device, generator=gen))[..., u]
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            x = integrate(lambda x, t: net(x, gone, mask, torch.full((len(x),), t, device=x.device), base), x, steps)
        return rejoin(x, base, gone, mask, (0, 0, 0)), gone

    return decode


def main(c, experiment, *variants):
    run = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/signs.json"), key=lambda q: q.stat().st_mtime).parent
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    new = yaml.safe_load(Path("methods/plan_render_refine/config.yaml").read_text())["method"]
    cfg["method"] = new | cfg["method"] | dict(refiner=new["refiner"] | dict(kind="sample", folds=0, own=1.0), decode=new["decode"])
    if TRY:
        cfg["method"]["debug_limit"], cfg["method"]["refiner"]["batch"] = 40, 8
    out = Path("/dev/shm/transport_pilot")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("transport_pilot")))
    m.load(run / "checkpoints")
    va, S, fk = split(c), Scorer(c), fk_model()
    gt = [np.asarray(t, np.float32) for t in va.targets]
    cpu = fk_model("cpu")
    natural, ref = Natural(c, cpu if DEV == "cpu" else fk, gt), {i: movement(cpu, x) for i, x in enumerate(gt)}
    texts = [x["text"] for x in va.inputs]
    frames, plans, stock = m.length(m.words.summary(texts)), m._plans(texts), {}

    def score(name, y, **more):
        S(name, y)
        save(name, y)
        n = natural(range(len(y)), y) | moving(cpu, dict(enumerate(y)), ref)
        print("      ", {a: round(float(b), 3) for a, b in n.items()}, flush=True)
        with open(ROOT / "transport_pilot.jsonl", "a") as f:
            f.write(json.dumps(dict(corpus=c, name=name, **more, **{a: float(b) for a, b in n.items()}, body=float(S.last["body"].mean()), hand=float(S.last["hand"].mean()), signs=float(np.mean([100 * S.last[k].sum() / S.n.sum() for k in S.last if k not in ("body", "hand")])))) + "\n")

    for v in variants:
        q = dict(pairs="held", parts="all", cond="0", s="0.2", window="16", loss="square", layers="6", width="384", steps="4000") | dict(k.split("=") for k in v.split(",") if "=" in k)
        if q["pairs"] not in stock:
            net = None
            if q["pairs"].isdigit():
                net = m._network()
                net.load_state_dict(torch.load(ROOT / "ckpt" / f"render_{c}[sched=flat,seed=1].pt", map_location="cpu", weights_only=False)[int(q["pairs"]), 0.998])
                net.eval()
            stock[q["pairs"]] = held(m, run, c) if q["pairs"] == "held" else right_shapes(m, run, c) if q["pairs"] == "true" else as_used(m, run, c, net)
        pairs, s = stock[q["pairs"]], float(q["s"])
        sigma = spread(pairs.more["base"], pairs.x, pairs.ok)
        torch.manual_seed(0)
        rng = np.random.default_rng(1)
        net, ema = (Transport(PARTS[q["parts"]], int(q["width"]), int(q["layers"]), window=int(q["window"]), cond=q["cond"] == "1").to(DEV) for _ in range(2))
        ema.load_state_dict(net.state_dict())
        hp = m.hparams["refiner"] | dict(steps=int(q["steps"]))
        step, t0, seen = m._optimiser(net, hp), time.time(), []
        print(f"\n== {v} | {len(pairs.len)} pairs, {sum(w.numel() for w in net.parameters()) / 1e6:.1f} M weights, spread of the residual: trunk and arms {float(sigma[:30].pow(2).mean().sqrt()):.3f}, fingers {float(sigma[30:120].pow(2).mean().sqrt()):.3f}, face {float(sigma[120:].pow(2).mean().sqrt()):.3f}", flush=True)
        net.train()
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(pairs, hp["batch"], rng)):
            B = pairs.batch(ids, rng)
            t = torch.rand(len(ids), device=DEV)
            x, w = B["base"], t[:, None, None]
            xt = (1 - w) * (x + s * sigma * torch.randn_like(x)) + w * B["x"]
            with m._amp():
                x1 = net(xt, B["gone"].round(), B["mask"], t, x)
            if q["parts"] == "arms":
                x1 = torch.cat((x1[..., :30], B["x"][..., 30:120], x1[..., 120:]), -1)
            if q["parts"] == "fingers":
                x1 = torch.cat((B["x"][..., :30], x1[..., 30:120], B["x"][..., 120:]), -1)
            L = (square_losses if q["loss"] == "square" else refine_losses)(m._joints, x1, B, B["mask"], sigma)
            step(sum(hp["weights"][k] * a for k, a in L.items()), it)
            ema_update(ema, net, it)
            seen.append(torch.stack([a.detach() for a in L.values()]))
            if it % 500 == 0 or it == hp["steps"]:
                print(f"  step {it}, {(time.time() - t0) / 60:.0f} min:", dict(zip(L, torch.stack(seen).mean(0).cpu().numpy().round(3).tolist())), flush=True)
                seen = []
        ema.eval().requires_grad_(False)
        tag = f"{c}_transport[{v}]"
        torch.save(dict(net=ema.state_dict(), sigma=sigma, variant=q), ROOT / "ckpt" / f"{tag}.pt")
        m._decode = decoder(m, ema, s, sigma)
        with torch.no_grad():
            score(tag, m._generate(plans, texts, frames, m.hparams["decode"]), variant=v)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(*sys.argv[1:])
