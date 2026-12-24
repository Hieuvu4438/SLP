"""Variants of the refiner on the renderer's own training clips: loss, starting noise, guidance by an early state. (GPU pilot)

usage: flow_pilot.py <corpus> <experiment> <variant> [<variant> ...]
A variant is a comma-separated list of
  loss=robust|square    smooth L1 and distances, or squares: only squares lead to the conditional mean that a flow needs
  noise=white|match     white in time, or with the autocorrelation of the residual (reference - rendering), as the Gaussian
                        process sources of TSFlow (arXiv 2410.03024)
  see=all|plan|none     the sentence and the signs | the signs only | neither: it knows the rendering only
  init=own|new          weights of the renderer, or from scratch
  window=<n>            attention to n steps of 2 frames on both sides (0 = the whole clip)
  steps=<n>
Early states of the averaged weights are kept (EARLY) and tried as guides: clean motion = strong + (w - 1) * (strong - early), as in
autoguidance (arXiv 2406.02507). Every setting: DTW, signs, distance to the reference, amplitude and pace of the decoded
validation split for several spreads of the noise, with the amplification of the predicted movement (LIFT).
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import lifting
import numpy as np
import torch
import yaml
from final import Natural, movement, moving
from kit import DEV, ROOT, Scorer, fk_model, save, split
from torch import nn
from torch.nn import functional as F

import methods.plan_render_refine.method as M
from methods.plan_render_refine.clips import Clips, buckets
from methods.plan_render_refine.layers import ema_update
from methods.plan_render_refine.refiner import Refiner, integrate, refine_losses, rejoin, spread
from slp.registry import get_method
from slp.tracking.run import RunContext


EARLY, LIFT = (250, 500, 1000), dict(phoenix=[2.0, 1.67, 1.75])  # LIFT: what the method's rule gives for the networks of the pilot
TRY = os.environ.get("TRY", "")  # TRY=_try: a few clips on the CPU, to see that everything runs
SETTINGS = [(0.5, 0, 1), (0.7, 0, 1), (1.0, 0, 1), (0.5, 500, 1.5), (0.5, 500, 2), (0.5, 250, 2), (0.7, 500, 2)]  # noise, guide, weight
if TRY:
    EARLY, SETTINGS = (1, 2), [(0.5, 0, 1), (0.5, 1, 2)]


class Flow(Refiner):
    see, window = "all", 0

    def encode(self, sign, p, mask, signer, meaning=None):
        return super().encode(sign, torch.zeros_like(p) if self.see == "none" else p, mask, signer, meaning)


def near(self, args):
    """limits the attention of a block to `window` steps on both sides"""
    x, mask, pos, *rest = args
    return x, mask[:, None] & ((pos[:, :, None] - pos[:, None]).abs() <= self.window), pos, *rest


def kernel(pairs, sigma, reach=48):
    """share of the residual that is one offset per clip, and the filter that gives white noise the autocorrelation in
    time of the rest"""
    r = ((pairs.x - pairs.more["base"]) / sigma)[:, :30]
    own = torch.zeros(len(r), dtype=torch.long, device=r.device)
    own[torch.as_tensor(pairs.off[1:-1], device=r.device)] = 1
    own, n = own.cumsum(0), torch.as_tensor(np.diff(pairs.off), device=r.device)
    mean = torch.zeros(len(n), 30, device=r.device).index_add_(0, own, r) / n[:, None]
    fixed = float((mean[own] ** 2).mean() / (r**2).mean())
    r = r - mean[own]
    R = torch.stack([(r[: len(r) - k] * r[k:])[own[: len(r) - k] == own[k:]].mean() for k in range(reach + 1)])
    R = R / R[0]
    print(f"residual: {fixed:.2f} of its variance is an offset of the clip, autocorrelation of the rest at 1, 2, 5, 10, 20, 30 frames:", [round(float(R[k]), 2) for k in (1, 2, 5, 10, 20, 30)], flush=True)
    taper = 0.5 + 0.5 * torch.cos(torch.arange(reach + 1, device=r.device) * np.pi / (reach + 1))
    full = torch.cat((R * taper, (R * taper)[1:].flip(0)))
    h = torch.fft.fft(torch.fft.fft(full).real.clamp_min(0).sqrt()).real.roll(reach) / len(full)
    return h / h.pow(2).sum().sqrt(), fixed


def noise(shape, h=None, generator=None):
    if h is None:
        return torch.randn(shape, device=DEV, generator=generator)
    (b, t, c), (h, fixed) = shape, h
    z = torch.randn((b * c, 1, t + len(h) - 1), device=DEV, generator=generator)
    z = F.conv1d(z, h[None, None]).view(b, c, t).transpose(1, 2)
    return (1 - fixed) ** 0.5 * z + fixed**0.5 * torch.randn((b, 1, c), device=DEV, generator=generator)


def sampler(h, method=None, guide=None, w=1.0):
    """guide: weaker network, read anew because its own encoder belongs to it"""

    @torch.no_grad()
    def sample(net, h_, layout, signer, base, p, sigma, tau=1.0, steps=6, generator=None, text=None, slow=(0, 0, 0)):
        def clean(x, t):
            t = torch.full((len(x),), t, device=x.device)
            y = net(h_, layout, signer, x, base, p, t, text).float()
            if guide is None or w == 1:
                return y
            return y + (w - 1) * (y - guide(method.seen_by_guide[0], layout, signer, x, base, p, t, method.seen_by_guide[1]).float())

        x = base + tau * sigma * noise(base.shape, h, generator)
        x = integrate(clean, x, steps)
        return rejoin(x, base, p, layout[3], slow)

    return sample


def with_guide(m, h, state, net, w):
    """a sampler that is guided away from an early state of the refiner; the early state also reads the plan itself"""
    net.load_state_dict(state)
    net.eval()
    read = type(m)._read.__get__(m)

    def both(which, texts, plans, frames, hide=0.0):
        if which is m.refiner:
            m.asked = texts, plans, frames
        return read(which, texts, plans, frames, hide)

    encode = m.refiner.__class__.encode

    def again(self, sign, p, mask, signer, meaning=None):
        if self is m.refiner:
            memory, own = read(net, *m.asked)
            m.seen_by_guide = encode(net, sign, p, mask, signer, own)[0], memory
        return encode(self, sign, p, mask, signer, meaning)

    m._read, m.refiner.encode = both, again.__get__(m.refiner)
    return sampler(h, m, net, w)


def square_losses(joints, x1, y, mask, sigma):
    """the same three terms as squares, brought to a similar size"""
    w, ok, m = mask.float() / mask.sum(), y["ok"].float(), mask.float()
    e = ((x1 - y["x"]) / sigma) ** 2
    hand = torch.stack((e[..., 30:75].mean(-1), e[..., 75:120].mean(-1)), -1)
    pose = ((e[..., :30].mean(-1) + 0.3 * e[..., 120:].mean(-1) + (hand * ok).mean(-1)) * w).sum()
    db, dh = (a - b for a, b in zip(joints(x1), (y["body"], y["hands"])))
    joint = 100 * ((db.pow(2).sum(-1).mean(-1) + (dh.pow(2).sum(-1).mean(-1) * ok).mean(-1)) * w).sum()
    vb, vh = db[:, 1:] - db[:, :-1], dh[:, 1:] - dh[:, :-1]
    speed = 2500 * ((vb.pow(2).sum(-1).mean(-1) + (vh.pow(2).sum(-1).mean(-1) * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w[:, 1:] * m[:, :-1]).sum()
    return dict(pose=pose, joint=joint, speed=speed)


def forward(m, net, pairs, B, ids, t, h, hide=0.0):
    x, gone, item, s = B["base"], B["gone"].round(), B["item"], B["signer"]
    s = torch.where(torch.rand(len(s), device=DEV) < hide, net.hidden, s)
    c = t[:, None, None]
    xt = (1 - c) * (x + m.sigma * noise(x.shape, h)) + c * B["x"]
    with m._amp():
        memory, meaning = m._read(net, [pairs.texts[i] for i in ids], [[q[0] for q in pairs.items[i][1:-1]] for i in ids], B["frames"])
        e, _ = net.encode(B["g"], item.float(), item, s, meaning)
        return net(e, [B[k] for k in ("a", "e", "own", "mask")], s, xt, x, gone, t, memory).float()


@torch.no_grad()
def recall(m, net, sets, h, times=(0.02, 0.3, 0.6)):
    """error of the predicted clean motion / error of the rendering"""
    net.eval()
    for name, pairs in sets.items():
        rng, e = np.random.default_rng(0), np.zeros((len(times) + 1, 2))
        for ids in np.array_split(np.argsort(pairs.len)[:: max(1, len(pairs.len) // 512)], 16):
            B = pairs.batch(ids, rng, stretch=0.0)
            k = torch.cat((B["mask"][..., None], B["mask"][..., None] & (B["ok"] > 0)), -1).float()
            for j, x1 in enumerate([B["base"]] + [forward(m, net, pairs, B, ids, torch.full((len(ids),), t, device=DEV), h) for t in times]):
                d = ((x1 - B["x"]) / m.sigma).abs()
                e[j] += float((d[..., :30].mean(-1) * k[..., 0]).sum()), float(((d[..., 30:75].mean(-1) * k[..., 1]).sum() + (d[..., 75:120].mean(-1) * k[..., 2]).sum()))
        print(f"    {name}: error / error of the rendering at t = " + ", ".join(f"{t}: {a:.2f} {b:.2f}" for t, (a, b) in zip(times, e[1:] / e[0])), flush=True)


def renderings(m, run, c):
    """the renderer's own training clips in the style of their signer, and renderings of the validation split"""
    clips, unseen = m._finished(split(c, "train"), run)
    p = m._renderings(clips, unseen)
    va = split(c)
    texts = [x["text"] for x in va.inputs]
    v = Clips([np.asarray(t, np.float32) for t in va.targets], texts, ["?"] * len(texts), m._joints, m.unnormalise, m.dev)
    v.set_items([[(g, k + 1, k + 2) for k, g in enumerate(q)] for q, _ in m._plans(texts)], vocab=m.vocab)
    v = v.steady(m.hparams["refiner"]["steady"])
    rows, rng, o = [], np.random.default_rng(0), np.argsort(v.len)
    for s in range(0, len(o), 64):
        rows += m._rendered(m.renderer, v, {}, o[s : s + 64], True, rng)
    ids, x, ok, windows, signer, base, gone = zip(*rows)
    return p, v.moved(ids, x, ok, windows, torch.stack(signer), base=base, gone=gone)


def main(c, experiment, *variants):
    run = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/signs.json"), key=lambda q: q.stat().st_mtime).parent
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    new = yaml.safe_load(Path("methods/plan_render_refine/config.yaml").read_text())["method"]
    cfg["method"] = new | cfg["method"] | dict(refiner=new["refiner"] | dict(kind="sample", layers=8, start=1.0, folds=0, own=1.0), decode=new["decode"])
    if TRY:
        cfg["method"]["refiner"]["layers"] = cfg["method"]["renderer"]["layers"]
        cfg["method"]["debug_limit"], cfg["method"]["renderer"]["steps"], cfg["method"]["refiner"]["batch"] = 40, 4, 8
    out = Path("/dev/shm/flow_pilot")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("flow_pilot")))
    m.load(run / "checkpoints")
    m._decode = lifting.decoder(m, LIFT[c])
    print(run, "| plan:", m.plan, flush=True)
    pairs, seen = renderings(m, run, c)
    m.sigma = spread(pairs.more["base"], pairs.x, pairs.ok)
    own = spread(seen.more["base"], seen.x, seen.ok)
    print("spread of the residual, arms and trunk / fingers: training clips", *(round(float(m.sigma[a:b].pow(2).mean().sqrt()), 3) for a, b in ((0, 30), (30, 120))), "| validation", *(round(float(own[a:b].pow(2).mean().sqrt()), 3) for a, b in ((0, 30), (30, 120))), flush=True)
    va, S, fk = split(c), Scorer(c), fk_model()
    gt = [np.asarray(t, np.float32) for t in va.targets]
    natural, ref = Natural(c, fk_model("cpu") if DEV == "cpu" else fk, gt), {i: movement(fk_model("cpu"), x) for i, x in enumerate(gt)}
    cpu = fk_model("cpu")
    texts = [x["text"] for x in va.inputs]
    frames, plans = m.length(m.words.summary(texts)), m._plans(texts)
    size = (len(m.vocab), len(m.signers), cfg["method"]["renderer"]["width"], cfg["method"]["refiner"]["layers"], 8, 0.1)
    for v in variants:
        q = dict(see="all", init="own", noise="white", loss="robust", window="0", steps="4000") | dict(k.split("=") for k in v.split(",") if "=" in k)
        torch.manual_seed(0)
        rng, h = np.random.default_rng(1), kernel(pairs, m.sigma) if q["noise"] == "match" else None
        nets = []
        for _ in range(2):
            net = Flow(*size, text=m.words.width if q["see"] == "all" else 0, words=q["see"] == "all" and m.plan in ("words", "self")).to(DEV)
            net.see, net.window = q["see"], int(q["window"])
            if net.window:
                for b in net.blocks:
                    b = getattr(b, "b", b)
                    b.window = net.window
                    b.register_forward_pre_hook(near)
            nets.append(net)
        net, ema = nets
        if q["init"] == "own":
            mine = net.state_dict()
            net.load_state_dict({k: w for k, w in m.renderer.state_dict().items() if k in mine and w.shape == mine[k].shape and not k.startswith("post.3")}, strict=False)
        ema.load_state_dict(net.state_dict())
        hp = m.hparams["refiner"] | dict(steps=int(q["steps"]))
        step, t0 = m._optimiser(net, hp), time.time()
        print(f"\n== {v}", flush=True)
        net.train()
        early = {}
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(pairs, hp["batch"], rng)):
            B = pairs.batch(ids, rng)
            t = torch.rand(len(ids), device=DEV) if it % 2 else torch.sigmoid(torch.randn(len(ids), device=DEV))
            L = (square_losses if q["loss"] == "square" else refine_losses)(m._joints, forward(m, net, pairs, B, ids, t, h, hp["hide_signer"]), B, B["mask"], m.sigma)
            step(sum(hp["weights"][k] * w for k, w in L.items()), it)
            ema_update(ema, net, it)
            if it in EARLY:
                early[it] = {k: w.clone() for k, w in ema.state_dict().items()}
            if it % 1000 == 0 or it == hp["steps"]:
                print(f"  step {it}, {(time.time() - t0) / 60:.0f} min:", {k: round(float(w), 3) for k, w in L.items()}, flush=True)
                recall(m, ema, dict(train=pairs, validation=seen), h)
        ema.eval().requires_grad_(False)
        tag = f"{c}_flow[{v}]"
        torch.save(dict(net=ema.state_dict(), early=early, sigma=m.sigma, kernel=h, variant=q), ROOT / "ckpt" / f"{tag}.pt")
        m.refiner = ema
        for tau, k, w in SETTINGS:
            M.sample = with_guide(m, h, early[k], net, w) if k else sampler(h)
            with torch.no_grad():
                y = m._generate(plans, texts, frames, m.hparams["decode"] | dict(tau=tau))
            m._read = type(m)._read.__get__(m)
            name = f"tau {tau}" + (f", guide {k} w {w}" if k else "")
            S(f"{tag} {name}", y)
            save(f"{tag} {name}", y)
            n = natural(range(len(y)), y) | moving(cpu, dict(enumerate(y)), ref)
            print("      ", {a: round(float(b), 3) for a, b in n.items()}, flush=True)
            with open(ROOT / "flow_pilot.jsonl", "a") as f:
                f.write(json.dumps(dict(corpus=c, variant=v, tau=tau, guide=k, w=w, **{a: float(b) for a, b in n.items()}, body=float(S.last["body"].mean()), hand=float(S.last["hand"].mean()), signs=float(np.mean([100 * S.last[k].sum() / S.n.sum() for k in S.last if k not in ("body", "hand")])))) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    assert issubclass(Flow, nn.Module)
    main(*sys.argv[1:])
