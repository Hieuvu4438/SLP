"""Transport instead of sampling: a flow that carries the estimates of a network to real motion and sees nothing but its own state: not
the sentence, not the plan, not even the estimate it started from. (GPU pilot)

The flow of cascade.py is told the draft and what the language model holds, so it learns to draw a motion for this sentence, and the
squared error of a draw is twice that of the mean. Told nothing, a flow from the estimates to real motion can only learn the short way
from one distribution to the other (posterior-mean rectified flow, arXiv 2410.00418; same finding in plan_render_refine, docs/slp_redesign).

usage: carry.py <corpus> <run> <variant> ...        the network <run> is not changed; its estimates of the training clips are cached
A variant is a comma-separated list of  told=1 (control: the flow also sees the estimate)   second=0.25 (share of the tokens at a second noise
level)   spread=0.3 (starting noise)   window=8 (tokens seen on both sides)   steps=4000   sure=usual (evidence asked for, training and use)
Rows: the estimates; everything carried; arms and trunk only faster than 0.5, 1, 2 Hz, fingers and face carried whole."""

import json
import math
import sys
import time
from pathlib import Path

import kit
import numpy as np
import torch
from common import split
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.cascade import PARTS, PartBlock, attend
from methods.articulator_flow.infer import Generator, clearness
from methods.articulator_flow.language import sample_smooth_gp_noise, timestep_embed
from methods.articulator_flow.plans import END, GAP, START
from methods.articulator_flow.prototypes import bridge
from methods.articulator_flow.train import CORPORA
from methods.plan_render_refine.renderer import slower

dev = "cuda" if torch.cuda.is_available() else "cpu"
part = torch.tensor([1.0] * 32 + [1.5] * 32 + [1.35] * 32 + [1.35] * 32, device=dev)
part = part / part.mean()


class Near(PartBlock):
    """a block whose streams see only `window` tokens on both sides"""

    def forward(self, x, c, seen):
        b, p, m, w = x.shape
        s = self.steer(c).chunk(9, -1)
        h = self.norm[0](x) * (1 + s[0]) + s[1]
        key = seen[:, None].expand(b, p, m, m).reshape(b * p, 1, m, m)
        h = attend(*self.qkv[0](h).reshape(b * p, m, -1).chunk(3, -1), self.heads, key, True).view(b, p, m, w)
        x = x + s[2] * self.drop(self.out[0](h))
        h = (self.norm[1](x) * (1 + s[3]) + s[4]).transpose(1, 2).reshape(b * m, p, w)
        h = attend(*self.qkv[1](h).chunk(3, -1), self.heads, None, False).view(b, m, p, w).transpose(1, 2)
        x = x + s[5] * self.drop(self.out[1](h))
        return x + s[8] * self.drop(self.ffn(self.norm[2](x) * (1 + s[6]) + s[7]))


class Carrier(nn.Module):
    """latents [B,M,D] at times t [B,M] -> velocity; it sees its own state and the times, and with `told` the start of the way"""

    def __init__(self, latent=128, width=384, depth=6, heads=6, window=8, told=False, drop=0.1):
        super().__init__()
        d, self.window, self.told = latent // PARTS, window, told
        self.enter = nn.ModuleList(nn.Linear(d * (1 + told), width) for _ in range(PARTS))
        self.part = nn.Parameter(torch.randn(PARTS, 1, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Near(width, heads, drop) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.ModuleList(nn.Linear(width, d) for _ in range(PARTS))
        for q in self.leave:
            nn.init.zeros_(q.weight), nn.init.zeros_(q.bias)

    def forward(self, y, t, tok, start):
        z = torch.stack([f(torch.cat([y.unflatten(-1, (PARTS, -1))[:, :, k], *([start.unflatten(-1, (PARTS, -1))[:, :, k]] if self.told else [])], -1)) for k, f in enumerate(self.enter)], 1) + self.part
        c = self.time(timestep_embed(t.reshape(-1), 64)).view(*t.shape, -1)[:, None] + self.part
        pos = torch.arange(y.shape[1], device=y.device)
        near = (pos[:, None] - pos[None]).abs()
        seen = tok[:, None] & (near <= self.window)[None] | (near == 0)[None]
        for f in self.blocks:
            z = f(z, c, seen)
        z = self.norm(z)
        return torch.cat([f(z[:, k]) for k, f in enumerate(self.leave)], -1) * tok[..., None]


@torch.no_grad()
def estimates(g, c, d, sure, batch=32):
    """what the network shows for every training clip that has a plan, on the clip's own time line, asked as in use -> latents by clip"""
    args = torch.load(f"outputs/caf_improve/ckpt/{c}/{run}.pt", map_location="cpu", weights_only=True)["args"]
    plan, net, out = json.load(open(args["plans"].format(corpus=c)))["train"], g.net, {}
    ids = [i for i in range(len(d["y"])) if plan[d["names"][i]]]
    ids.sort(key=lambda i: len(d["y"][i]))
    for q in range(0, len(ids), batch):
        at = ids[q : q + batch]
        n = torch.tensor([len(d["y"][i]) for i in at], device=dev)
        tm = torch.arange(int(n.max()), device=dev)[None] < n[:, None]
        p = [plan[d["names"][i]] for i in at]
        text, mask = g.tok.encode_batch([d["texts"][i] for i in at], device=dev)
        lang = torch.full((len(at),), CORPORA[c][1], device=dev)
        by = torch.zeros_like(lang) if g.share else None
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            P = g.book.batch([[w for w, *_ in x] for x in p], [np.array([z[1:] for z in x]).reshape(-1, 2) for x in p], dev)
            R = net.read(text, mask, lang, P["sign"], P["pieces"], P["item"], who=by)
            a, e = (P["cut"] * n[:, None, None]).unbind(-1)
            z = clearness(sure, net.usual[P["sign"]]).masked_fill((P["sign"] == START) | (P["sign"] == END) | (P["sign"] == g.book.index.get(GAP, -1)), float("nan"))
            src = net.source(bridge(net.prototypes(P["sign"], P["pieces"], z, lang, a, e, P["item"]), P["sign"], g.book.index.get(GAP)), a, e, P["item"], tm)
            noise = sample_smooth_gp_noise((*tm.shape, net.latent_dim), device=dev, ell=net.gp_ell)
            y = net.rollout(text, mask, lang, tm, noise, net.anchors(R["state"], a, e, P["item"], tm, z), g.feel, by, base=src)
        for i, v, k in zip(at, y.float().cpu(), n.tolist()):
            out[i] = v[:k].half().clone()
    return out


def train(pairs, v):
    """pairs: (start, real) latents of one clip on one time line"""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = Carrier(window=int(v["window"]), told=bool(v["told"])).to(dev)
    ema = {k: q.detach().clone() for k, q in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.99), weight_decay=0.01)
    size, t0, seen = np.array([len(a) for a, _ in pairs]), time.time(), []
    order = size.argsort(kind="stable")
    for it in range(1, int(v["steps"]) + 1):
        k = rng.integers(0, max(1, len(order) - 256))
        at = rng.choice(order[k : k + 256], 64, replace=len(order) < 64)
        n = torch.tensor(size[at], device=dev)
        x0, y = (pad_sequence([pairs[i][s] for i in at], batch_first=True).to(dev).float() for s in (0, 1))
        tok = torch.arange(y.shape[1], device=dev)[None] < n[:, None]
        start = x0 + v["spread"] * sample_smooth_gp_noise(y.shape, device=dev, ell=1.15)
        u, w = torch.rand(2, len(at), 1, device=dev)
        t = torch.where(torch.rand(tok.shape, device=dev) < v["second"], w, u)
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            f = net(((1 - t)[..., None] * start + t[..., None] * y) * tok[..., None], t, tok, x0)
        loss = (((f.float() - (y - start)).square() * part).mean(-1) * tok).sum() / tok.sum()
        opt.param_groups[0]["lr"] = 3e-4 * min(1, it / 300)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, q in net.state_dict().items():
                ema[k].lerp_(q, 1 - min(0.998, it / (it + 10)))
        seen.append(loss.detach())
        if it % 1000 == 0 or it == int(v["steps"]):
            print(f"   step {it} loss {torch.stack(seen).mean():.4f} ({time.time() - t0:.0f} s)", flush=True)
            seen = []
    net.load_state_dict(ema)
    return net.eval()


@torch.no_grad()
def carry(net, x, spread, seeds, steps=16):
    """second order steps, short at both ends"""
    n = torch.tensor([len(a) for a in x], device=dev)
    tok = torch.arange(int(n.max()), device=dev)[None] < n[:, None]
    start = pad_sequence(x, batch_first=True).to(dev).float()
    noise = pad_sequence([sample_smooth_gp_noise((1, len(a), a.shape[-1]), device=dev, ell=1.15, generator=torch.Generator(dev).manual_seed(s))[0] for a, s in zip(x, seeds)], batch_first=True)
    y, T = (start + spread * noise) * tok[..., None], [math.sin(math.pi / 2 * k / steps) ** 2 for k in range(steps + 1)]

    def v(y, t):
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            return net(y, torch.full(tok.shape, t, device=dev), tok, start).float()

    for a, b in zip(T[:-1], T[1:]):
        f = v(y, a)
        y = y + (b - a) * (f if b == 1 else (f + v(y + (b - a) * f, b)) / 2)
    return y, tok


if __name__ == "__main__":
    c, run, *variants = sys.argv[1:]
    codec_out = torch.no_grad()(lambda y, tok: g.codec.decode(inverse(y, tok), tok, g.fk).pose_133.float().cpu().numpy())
    g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", dev)
    d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    va, S = split(c), kit.Scorer(c)
    plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    seen, inverse = [], g.scale.inverse
    g.scale.inverse = lambda y, tm: (seen.append([v[:k].float().cpu().clone() for v, k in zip(y, tm.sum(1).tolist())]), inverse(y, tm))[1]
    cache, small = Path("outputs/caf_improve/carry"), int(next((a[6:] for a in variants if a.startswith("small=")), 0))
    cache.mkdir(exist_ok=True)
    free = [len(np.asarray(x)) for x in np.load(f"outputs/caf_improve/pred/{c}_anchor_{run}_usual.npz").values()]
    if small:
        va.inputs, plans, free = va.inputs[:small], plans[:small], free[:small]
        d = {k: v[: 4 * small] for k, v in d.items() if isinstance(v, list)}
    start, shown = {}, {}
    for q in [a for a in variants if not a.startswith("small=")]:
        v = dict(told=0, second=0.25, spread=0.3, window=8, steps=4000, sure="usual") | {k: (x if k == "sure" else float(x)) for k, x in (z.split("=") for z in q.split(",") if z != "-")}
        ask = v["sure"]
        if ask not in start:
            t0, file = time.time(), cache / f"{c}_{run}_{ask}{small or ''}.pt"
            if not file.exists():
                torch.save(estimates(g, c, d, ask), file)
            seen.clear()
            shown[ask] = g(va.inputs, plans, frames=free, sure=ask)
            start[ask] = torch.load(file, weights_only=True), [x for b in seen for x in b]
            old, new = start[ask]
            spread = lambda L: torch.cat([x.float() - x.float().mean(0) for x in L]).std(0).unflatten(0, (4, -1)).mean(-1).tolist()  # noqa: E731
            print(f"{c} {run} asked {ask}: {len(old)} estimates of training clips ({time.time() - t0:.0f} s); movement in a clip, by stream: training", " ".join(f"{x:.2f}" for x in spread(old.values())),
                  "| validation", " ".join(f"{x:.2f}" for x in spread(new)), "| real", " ".join(f"{x:.2f}" for x in spread([d["y"][i] for i in old])), flush=True)
            if not small:
                S(f"{run} {ask}: estimates", shown[ask])
        old, new = start[ask]
        net = train([(x, d["y"][i]) for i, x in old.items()], v)
        out = []
        for s in range(0, len(new), 64):
            y, tok = carry(net, new[s : s + 64], v["spread"], range(s, s + 64))
            x = codec_out(y, tok)
            out += [a[: 4 * k].copy() for a, k in zip(x, tok.sum(1).tolist())]
        tag = q.replace(",", "_").replace("=", "") if q != "-" else "plain"
        for hz in (0, 0.5, 1, 2):
            mix = []
            for a, b in zip(shown[ask], out):
                x = b.copy()
                if hz:
                    x[:, :30] = b[:, :30] - slower(torch.from_numpy(b[None, :, :30] - a[None, :, :30]), torch.ones(1, len(a)), hz)[0].numpy()
                mix.append(x)
            name = f"anchor_{run}_carry_{tag}_{hz}"
            np.savez(f"outputs/caf_improve/pred/{c}_{name}.npz", **{str(i): x for i, x in enumerate(mix)})
            if not small:
                S(name, mix)
