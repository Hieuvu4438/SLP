"""Where should a flow model of signing put its noise: one level for the clip, random steps, or whole signs? (GPU pilot)

Two papers say that with one noise level for the whole sample a flow model can solve its task from the neighbourhood, learns
little about the content and ignores parts of the condition.
  Self-Flow (Chefer et al., ICML 2026, arXiv 2603.06507): a random quarter of the tokens gets a second noise level, and an early
  layer predicts a later layer of the averaged network, which sees all tokens at the lower one of both levels.
  Semantic Self-Flow (ICLR 2027 submission 38191): the stronger noise goes where only the condition can help.
The condition of signing is the sign. Movement is smooth: noise_hides.py shows how much smoothing alone restores without any
knowledge of the sign (a random step at noise 0.95 three quarters, one hidden sign half to two thirds, four in a row a third).

usage: noise_place.py <corpus> <experiment> <variant> [<variant> ...]
A variant is a comma-separated list of
  task=plan|carry        plan: from noise to motion; every frame knows its planned sign and its place in it (states of the frozen
                         renderer), never the rendering | carry: from the rendering to real motion, as in transport_pilot.py
  place=one|random|sign  noise levels; sign = a run of whole signs, at most half of them, on half of the clips, random steps on the others
  shift=<a>              place=one: more training at strong noise, noise level u -> a u / (1 + (a - 1) u) (1 = uniform)
  feat=<w>               weight of the feature loss (0 = none)
  pairs=, parts=, s=, window=, layers=, width=, steps=   as in transport_pilot.py (carry only: pairs, parts, s)
  again=1                carry: rectified flow once more (Liu et al., arXiv 2209.03003). The stored network of the variant without this
                         word carries every training clip; it then goes on learning on these pairs of beginning and end. No convex
                         cost of the way can grow by that, and a shorter way to the same distribution is a smaller distance to the
                         reference at the same liveliness
  begin=lift             carry: from the lifted rendering, whose predicted movement of 1-3 Hz already has its real size
  go=1                   carry: goes on from the stored network of place=random,feat=0.5 instead of from nothing
  fast=<Hz>              carry: the way ends at the real motion whose slower part is the rendered one, so the network only learns what is
                         faster; used the same way. Without this word the whole real motion is the end (fast_part.py splits it afterwards)
  seed=<n>               of the training
Besides the usual scores, `plan` is tested on real validation clips, as in appendix B of the second paper: one sign of the plan is
exchanged. sensitivity = relative change of the prediction in the frames of this sign; recognition = share of the signs that are
easier to restore under the true plan (chance 50 %).
"""

import copy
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
from lifting import BANDS, GROUPS, between, rendered
from torch import nn
from torch.nn import functional as F
from transport_pilot import PARTS, as_used, held, right_shapes

from methods.plan_render_refine.clips import buckets
from methods.plan_render_refine.layers import Block, ema_update, rope, time_features
from methods.plan_render_refine.refiner import integrate, rejoin, spread, to_time_line
from methods.plan_render_refine.renderer import ARM, lowered, slower
from slp.registry import get_method
from slp.tracking.run import RunContext

TRY = os.environ.get("TRY", "")
LEVELS = (0.2, 0.4, 0.6, 0.8)


class StepBlock(Block):
    """a Block with a condition of its own for every step: c [B,N,d]"""

    def forward(self, x, see, pos, c):
        b, n, d = x.shape
        s1, r1, g1, s2, r2, g2 = self.ad(c).chunk(6, -1)
        q, k, v = self.qkv(self.n1(x) * (1 + r1) + s1).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q, pos), rope(k, pos), v, attn_mask=see[:, None], dropout_p=self.drop if self.training else 0.0)
        x = x + (1 + g1) * F.dropout(self.o(y.transpose(1, 2).reshape(b, n, d)), self.drop, self.training)
        return x + (1 + g2) * F.dropout(self.ff(self.n2(x) * (1 + r2) + s2), self.drop, self.training)


class Flow(nn.Module):
    """motion [B,T,133] whose steps of 2 frames stand at their own times of the flow [B,T/2] (0 start, 1 data) -> clean motion"""

    def __init__(self, keep, plan=0, d=384, layers=6, heads=6, window=16, drop=0.1):
        super().__init__()
        self.keep, self.window, self.early, self.late, k = keep, window, round(0.3 * layers), round(0.7 * layers), len(keep)
        self.inp, self.down = nn.Conv1d(k + 3, d, 5, padding=2), nn.Conv1d(d, d, 4, 2, 1)
        self.plan = nn.Sequential(nn.LayerNorm(plan), nn.Linear(plan, d)) if plan else None
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([StepBlock(d, heads, cond=d, drop=drop) for _ in range(layers)])
        self.up, self.out = nn.ConvTranspose1d(d, d, 4, 2, 1), nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, k, 5, padding=2))
        self.guess = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))  # early layer -> late layer of the averaged network
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, gone, mask, t, plan=None, only=False):
        """-> clean motion, early state, late state; only: the late state alone"""
        n, m, seen = x.shape[1], mask[:, None].float(), (1 - gone).repeat_interleave(45, -1)
        z = torch.cat((x[..., :30], x[..., 30:120] * seen, x[..., 120:]), -1)[..., self.keep]
        z = self.inp(torch.cat((z, gone, t.repeat_interleave(2, 1)[:, :n, None]), -1).transpose(1, 2) * m)
        if plan is not None:
            z = z + self.plan(plan).transpose(1, 2)
        skip = F.gelu(z) * m
        y = self.down(skip).transpose(1, 2)
        half = (F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0)[:, : y.shape[1]]
        pos = torch.arange(y.shape[1], device=y.device)[None].expand(len(x), -1)
        see = half[:, None] & ((pos[:, :, None] - pos[:, None]).abs() <= (self.window or 10**6))
        see = see | torch.eye(y.shape[1], dtype=torch.bool, device=y.device)  # steps after the end see themselves
        c, early, late = self.time(time_features(t.flatten())).view(*t.shape, -1), None, None
        for k, b in enumerate(self.blocks, 1):
            y = b(y, see, pos, c)
            early, late = y if k == self.early else early, y if k == self.late else late
            if only and k == self.late:
                return late
        d = self.out(self.up(y.transpose(1, 2))[..., :n] + skip).transpose(1, 2).float()
        base = torch.zeros_like(x) if self.plan is not None else x  # from noise nothing is kept
        return base.index_add(-1, torch.tensor(self.keep, device=x.device), d), early, late


def times(place, own, items, shift=1.0):
    """time of the flow of every step [B,N] and of the averaged network's view [B]; own [B,N] sign of every step, items [B] their number"""
    b, n = own.shape
    u, v = torch.rand(2, b, device=own.device)
    if place == "one":
        u = 1 - shift * (1 - u) / (1 + (shift - 1) * (1 - u))
        return u[:, None].expand(b, n), u
    t, top = torch.where(torch.rand(b, n, device=own.device) < 0.25, v[:, None], u[:, None]), torch.maximum(u, v)
    if place == "sign":  # a run of 1 to half of the signs; all around it is cleaner
        run = 1 + (torch.rand(b, device=own.device) * (items // 2).clamp_min(1)).long()
        first = (torch.rand(b, device=own.device) * (items - run + 1)).long()
        hidden, here = (own >= first[:, None]) & (own < (first + run)[:, None]), torch.rand(b, device=own.device) < 0.5
        t = torch.where(here[:, None], torch.where(hidden, (u * v)[:, None], u[:, None]), t)
        top = torch.where(here, u, top)
    return t, top


def states(m, texts, names, frames, g, item, line):
    """what the frozen renderer knows about every frame: its planned sign, with the sentence around it, and its place in it [B,T,512]"""
    r = m.renderer
    with torch.no_grad(), m._amp():
        _, meaning = m._read(r, texts, names, frames)
        h, _ = r.encode(g, item.float(), item, torch.full((len(g),), r.hidden, device=g.device), meaning)
        a, e, i = line
        return h, lambda h: (h.gather(1, i[..., None].expand(-1, -1, r.d)) + r.phase(r.phases(a, e, i))).float()


@torch.no_grad()
def exchange(m, net, va, plans, texts, frames, size=32):
    """sensitivity and recognition: one sign of the plan is exchanged for a sign of another sentence"""
    gen, change, right = torch.Generator(DEV).manual_seed(0), {t: [] for t in LEVELS}, []
    order = np.argsort(frames)
    for s in range(0, len(order) - size + 1, size):
        ids = order[s : s + size]
        n, some = torch.tensor([frames[i] for i in ids], device=DEV), [texts[i] for i in ids]
        who = [(torch.full((len(ids),), k, device=DEV), w) for k, w in m._styles("share")]
        base, _, (a, e, i, mask), (g, _, item), *_ = m._render(m.renderer, [plans[k] for k in ids], some, n, who, m.hparams["decode"])
        x = torch.zeros_like(base)
        for b, k in enumerate(ids):  # the reference, first stretched to the predicted length, then warped to the rendering
            y = torch.from_numpy(np.asarray(va.targets[int(k)], np.float32)).to(DEV)
            x[b, : frames[k]] = F.interpolate(y.T[None], size=frames[k], mode="linear", align_corners=True)[0].T
        ok = (m.unnormalise(x)[..., 30:120].unflatten(-1, (2, 45)).abs().amax(-1) >= 1e-5) & mask[..., None]
        body, hands = m._joints(x)
        y = to_time_line(m._joints, base, dict(x=x, body=body, hands=hands, ok=ok, mask=mask))
        x, ok = y["x"], y["ok"]
        h, at = states(m, some, [q for q, _ in (plans[k] for k in ids)], n, g, item, (a, e, i))
        k = (1 + torch.rand(len(ids), device=DEV, generator=gen) * (item.sum(1) - 2)).long()  # never the still ends
        other = torch.roll(torch.arange(len(ids), device=DEV), 1 + int(torch.randint(len(ids) - 1, (1,), device=DEV, generator=gen)))
        h1 = h.clone()
        h1[torch.arange(len(ids)), k] = h[other, k[other]]
        here = ((i == k[:, None]) & mask).float()[..., None] * F.pad(ok.float().repeat_interleave(45, -1), (30, 13), value=1.0)
        gap = torch.zeros(2, len(ids), device=DEV)
        for t in LEVELS:
            for _ in range(2):
                xt = (1 - t) * torch.randn(x.shape, device=DEV, generator=gen) + t * x
                with m._amp():
                    y = [net(xt, 1 - ok.float(), mask, torch.full((len(ids), xt.shape[1] // 2), t, device=DEV), at(q))[0] for q in (h, h1)]
                gap += torch.stack([((q - x) ** 2 * here).sum((1, 2)) for q in y])
                change[t].append((((y[1] - y[0]) ** 2 * here).sum((1, 2)) / ((y[0] ** 2 * here).sum((1, 2)) + 1e-6)).sqrt())
        right.append(gap[0] < gap[1])
    r = torch.cat(right).float()
    return dict(recognition=100 * float(r.mean()), tests=len(r)) | {f"sensitivity_{t}": 100 * float(torch.cat(v).mean()) for t, v in change.items()}


@torch.no_grad()
def carried(m, net, pairs, s, sigma, steps=25, size=64):
    """the training clips again: base = beginning with its noise, x = where the network carries it"""
    c, rng, order = copy.copy(pairs), np.random.default_rng(0), pairs.keep[np.argsort(pairs.len[pairs.keep])]
    x, base, way = pairs.x.clone(), pairs.more["base"].clone(), []
    gen = torch.Generator(DEV).manual_seed(1)
    for k in range(0, len(order), size):
        ids = order[k : k + size]
        B = pairs.batch(ids, rng, stretch=0.0)
        a = B["base"].clone()
        a[..., net.keep] += (s * sigma * torch.randn(a.shape, device=DEV, generator=gen))[..., net.keep]
        with m._amp():
            b = integrate(lambda z, t: net(z, B["gone"].round(), B["mask"], torch.full((len(z), z.shape[1] // 2), t, device=DEV))[0], a, steps)
        way.append(((((b - a) / sigma) ** 2)[..., net.keep].mean(-1) * B["mask"]).sum() / B["mask"].sum())
        for i, u, v, n in zip(ids, a, b, B["frames"].tolist()):
            base[pairs.off[i] : pairs.off[i] + n], x[pairs.off[i] : pairs.off[i] + n] = u[:n], v[:n]
    c.x, c.more, c.ok = x, pairs.more | dict(base=base), pairs.more["gone"] < 0.5
    return c, float(torch.stack(way).mean())


LIFT = (2.0, 1.67, 1.75)  # what the method finds on PHOENIX for trunk + arms, jaw, expression


@torch.no_grad()
def lifted(m, pairs, size=64):
    """the same pairs from renderings whose predicted movement is multiplied as in the method; an arm at rest stays as it is"""
    c, rng, order = copy.copy(pairs), np.random.default_rng(0), pairs.keep[np.argsort(pairs.len[pairs.keep])]
    base = pairs.more["base"].clone()
    for k in range(0, len(order), size):
        ids = order[k : k + size]
        B = pairs.batch(ids, rng, stretch=0.0)
        up = 1 - lowered(B["gone"].round(), B["mask"])
        for u, f, band in zip(GROUPS, LIFT, (BANDS["band"], BANDS["band_face"], BANDS["band_face"])):
            more = (f - 1) * between(B["base"][..., u], B["mask"], *band)
            if u.stop == 30:
                for a in (0, 1):
                    more[..., ARM[a]] *= up[..., a, None]
            for i, v, n in zip(ids, more, B["frames"].tolist()):
                base[pairs.off[i] : pairs.off[i] + n, u] += v[:n]
    c.more = pairs.more | dict(base=base)
    return c


@torch.no_grad()
def only_fast(pairs, keep, hz, size=64):
    """the same pairs, where the references keep the slow part of the rendering in the channels `keep`"""
    c, rng, order, x = copy.copy(pairs), np.random.default_rng(0), pairs.keep[np.argsort(pairs.len[pairs.keep])], pairs.x.clone()
    for k in range(0, len(order), size):
        ids = order[k : k + size]
        B = pairs.batch(ids, rng, stretch=0.0)
        slow = slower(B["x"] - B["base"], B["mask"], hz)
        for i, v, n in zip(ids, slow, B["frames"].tolist()):
            x[pairs.off[i] : pairs.off[i] + n][:, keep] -= v[:n][:, keep]
    c.x = x
    return c


def decoder(m, net, task, s, sigma, steps=25, hz=0.0, lift=1):
    def decode(plans, texts, frames, hp, gen):
        styles, n = m._styles(hp["signer"]), torch.tensor(frames, device=m.dev)
        who = [(torch.full((len(plans),), k, device=m.dev), w) for k, w in styles]
        base, gone, line, (g, _, item), score, more = rendered(m, m.renderer, plans, texts, n, who, hp, lift=lift)
        mask, u, plan = line[3], net.keep, None
        base = m._formed(base, score, mask[..., None] & (gone < 0.5), hp) + more
        noise = torch.randn(base.shape, device=base.device, generator=gen)
        if task == "plan":
            x = noise
            h, at = states(m, texts, [q for q, _ in plans], n, g, item, line[:3])
            plan = at(h)
        else:
            x = base.clone()
            x[..., u] += (s * sigma * noise)[..., u]
        half = x.shape[1] // 2
        with m._amp():
            x = integrate(lambda x, t: net(x, gone, mask, torch.full((len(x), half), t, device=x.device), plan)[0], x, steps)
        return rejoin(x, base, gone, mask, [hz] * 3), gone

    return decode


def main(c, experiment, *variants):
    run = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/signs.json"), key=lambda q: q.stat().st_mtime).parent
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    new = yaml.safe_load(Path("methods/plan_render_refine/config.yaml").read_text())["method"]
    cfg["method"] = new | cfg["method"] | dict(refiner=new["refiner"] | dict(kind="sample", folds=0, own=1.0), decode=new["decode"])
    if TRY:
        cfg["method"]["debug_limit"], cfg["method"]["refiner"]["batch"] = 40, 8
    out = Path("/dev/shm/noise_place")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("noise_place")))
    m.load(run / "checkpoints")
    va, S, fk = split(c), Scorer(c), fk_model()
    gt = [np.asarray(t, np.float32) for t in va.targets]
    cpu = fk_model("cpu")
    natural, ref = Natural(c, cpu if DEV == "cpu" else fk, gt), {i: movement(cpu, x) for i, x in enumerate(gt)}
    texts = [x["text"] for x in va.inputs]
    frames, plans, stock = m.length(m.words.summary(texts)), m._plans(texts), {}

    for v in variants:
        q = dict(task="plan", place="one", shift="1", feat="0", pairs="share", parts="all", s="0.2", window="16", layers="6", width="384", steps="4000") | dict(k.split("=") for k in v.split(",") if "=" in k)
        own = "clips" if q["task"] == "plan" else q["pairs"]
        if own not in stock:
            if own == "clips":
                stock[own] = m._finished(split(c, "train"), run)[0].steady(m.hparams["refiner"]["steady"])
            else:
                stock[own] = held(m, run, c) if own == "held" else right_shapes(m, run, c) if own == "true" else as_used(m, run, c, None)
        pairs, s, feat, plan_task = stock[own], float(q["s"]), float(q["feat"]), q["task"] == "plan"
        torch.manual_seed(int(q.get("seed", 0)))
        rng = np.random.default_rng(1 + int(q.get("seed", 0)))
        net, ema = (Flow(PARTS[q["parts"]], m.renderer.d if plan_task else 0, int(q["width"]), int(q["layers"]), window=int(q["window"])).to(DEV) for _ in range(2))
        ema.eval().requires_grad_(False)
        if q.get("begin"):
            pairs = lifted(m, pairs)
        if q.get("fast"):
            pairs = only_fast(pairs, net.keep, float(q["fast"]))
        sigma = torch.ones(133, device=DEV) if plan_task else spread(pairs.more["base"], pairs.x, pairs.ok)
        if q.get("go"):
            net.load_state_dict(torch.load(ROOT / "ckpt" / f"{c}_noise[task=carry,parts={q['parts']},pairs={q['pairs']},place=random,feat=0.5].pt", map_location=DEV, weights_only=False)["net"])
        if q.get("again"):
            first = torch.load(ROOT / "ckpt" / f"{c}_noise[{','.join(k for k in v.split(',') if k.split('=')[0] not in ('again', 'steps'))}].pt", map_location=DEV, weights_only=False)
            net.load_state_dict(first["net"])
            pairs, way = carried(m, net.eval(), pairs, s, sigma)
            print(f"  the first network carries the training clips {way:.3f} far (mean square, in units of the residual)", flush=True)
        ema.load_state_dict(net.state_dict())
        hp = m.hparams["refiner"] | dict(steps=int(q["steps"]))
        step, t0, seen = m._optimiser(net, hp), time.time(), []
        print(f"\n== {v} | {len(pairs.keep)} clips, {sum(w.numel() for w in net.parameters()) / 1e6:.1f} M weights", flush=True)
        net.train()
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(pairs, hp["batch"], rng)):
            B = pairs.batch(ids, rng, stretch=0.0 if q.get("again") else 0.15)
            x, gone, plan = B["x"], 1 - B["ok"].float() if plan_task else B["gone"].round(), None
            t, top = times(q["place"], B["own"][:, ::2], B["item"].sum(1), float(q["shift"]))
            if plan_task:
                h, at = states(m, [pairs.texts[i] for i in ids], [[z[0] for z in pairs.items[i][1:-1]] for i in ids], B["frames"], B["g"], B["item"], [B[k] for k in ("a", "e", "own")])
                plan = at(h)
            start = torch.randn_like(x) if plan_task else B["base"] + (0 if q.get("again") else s) * sigma * torch.randn_like(x)
            w = t.repeat_interleave(2, 1)[..., None]
            with m._amp():
                x1, early, _ = net((1 - w) * start + w * x, gone, B["mask"], t, plan)
                if feat:
                    k = top[:, None, None]
                    with torch.no_grad():
                        late = ema((1 - k) * start + k * x, gone, B["mask"], top[:, None].expand_as(t), plan, only=True)
                    near = F.cosine_similarity(net.guess(early).float(), late.float(), dim=-1)
            if q["parts"] == "arms":
                x1 = torch.cat((x1[..., :30], x[..., 30:120], x1[..., 120:]), -1)
            if q["parts"] == "fingers":
                x1 = torch.cat((x[..., :30], x1[..., 30:120], x[..., 120:]), -1)
            L = square_losses(m._joints, x1, B, B["mask"], sigma)
            loss = sum(hp["weights"][k] * a for k, a in L.items())
            if feat:
                k = B["mask"][:, ::2].float()
                L["feature"] = 1 - (near * k).sum() / k.sum()
                loss = loss + feat * L["feature"]
            step(loss, it)
            ema_update(ema, net, it)
            seen.append(torch.stack([a.detach() for a in L.values()]))
            if it % 500 == 0 or it == hp["steps"]:
                print(f"  step {it}, {(time.time() - t0) / 60:.0f} min:", dict(zip(L, torch.stack(seen).mean(0).cpu().numpy().round(3).tolist())), flush=True)
                seen = []
        tag = f"{c}_noise[{v}]"
        torch.save(dict(net=ema.state_dict(), sigma=sigma, variant=q), ROOT / "ckpt" / f"{tag}.pt")
        more = exchange(m, ema, va, plans, texts, frames, 8 if TRY else 32) if plan_task else dict(way=carried(m, ema, lifted(m, stock[own]) if q.get("begin") else stock[own], s, sigma)[1])
        if more:
            print("      ", {a: round(b, 3) for a, b in more.items()}, flush=True)
        m._decode = decoder(m, ema, q["task"], s, sigma, hz=float(q.get("fast", 0)), lift=LIFT if q.get("begin") else 1)
        with torch.no_grad():
            y = m._generate(plans, texts, frames, m.hparams["decode"])
        S(tag, y)
        save(tag, y)
        n = natural(range(len(y)), y) | moving(cpu, dict(enumerate(y)), ref)
        print("      ", {a: round(float(b), 3) for a, b in n.items()}, flush=True)
        signs = float(np.mean([100 * S.last[k].sum() / S.n.sum() for k in S.last if k not in ("body", "hand")]))
        with open(ROOT / "noise_place.jsonl", "a") as f:
            f.write(json.dumps(dict(corpus=c, name=tag, variant=v, **more, **{a: float(b) for a, b in n.items()}, body=float(S.last["body"].mean()), hand=float(S.last["hand"].mean()), signs=signs)) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(*sys.argv[1:])
