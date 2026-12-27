"""Transport: the estimate of a network is carried to real motion; no motion is drawn for the sentence.

A network that learns by its error shows the mean of all motions a sentence may have: the right signs, but small and smooth. A flow
that is told the sentence, the plan or the estimate learns to draw one of those motions. The squared error of a draw is twice that of
the mean, and half of the signs are lost. The flow here starts from the estimate plus a little noise, ends at the real clip on the same
time line, and sees nothing but its own state (every layer a second to both sides) and the times. So all it can learn is the short way from the distribution
of the estimates to that of real motion (posterior-mean rectified flow, Ohayon et al. 2025; Freirich et al. 2021), and the signs that
the estimate shows stay.

Slow movement of the arms is where and in which posture somebody signs, which no sentence tells, and it costs most of the distance;
fast movement is what makes motion look alive and costs little. So the slow part of trunk and arms stays as estimated and the fast part
is carried; the fingers, whose mean is a half open hand that nobody shows, and the face are carried whole (`bands`). With `hold` the slow
part is put back after every step, so that the fast part and the hands are carried to go with the slow part that is shown.

It is learned last, from the finished network's estimates of the training clips.     usage: transport.py <corpus> <run> [options]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from .cascade import PARTS, PartBlock
from .language import sample_smooth_gp_noise, timestep_embed

WEIGHT = (1.0, 1.5, 1.35, 1.35)  # of the four streams in the error, as in train.py
FPS = 25.0


class Carrier(nn.Module):
    """latents [B,M,D] at times t [B] of the flow (0 = estimate, 1 = real) -> velocity. Four streams, as in cascade.py; every token
    sees `window` tokens on both sides. told = True: also the estimate, which makes it a flow that draws (control)"""

    def __init__(self, latent: int = 128, width: int = 384, depth: int = 6, heads: int = 6, window: int = 8, told: bool = False, dropout: float = 0.1):
        super().__init__()
        d = latent // PARTS
        self.shape = dict(latent=latent, width=width, depth=depth, heads=heads, window=window, told=told)
        self.window, self.told = window, told
        self.enter = nn.ModuleList(nn.Linear(d * (1 + told), width) for _ in range(PARTS))
        self.part = nn.Parameter(torch.randn(PARTS, 1, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(PartBlock(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.ModuleList(nn.Linear(width, d) for _ in range(PARTS))
        for q in self.leave:
            nn.init.zeros_(q.weight)
            nn.init.zeros_(q.bias)

    def forward(self, y: Tensor, t: Tensor, tok: Tensor, start: Tensor) -> Tensor:
        z = torch.cat([y, start], -1).unflatten(-1, (2, PARTS, -1)).transpose(-3, -2).flatten(-2) if self.told else y.unflatten(-1, (PARTS, -1))
        x = torch.stack([f(z[:, :, k]) for k, f in enumerate(self.enter)], 1) + self.part
        c = self.time(timestep_embed(t, 64))[:, None, None] + self.part
        at = torch.arange(y.shape[1], device=y.device)
        far = (at[:, None] - at[None]).abs()
        seen = tok[:, None] & (far <= self.window) | (far == 0)  # tokens after the end see themselves
        for f in self.blocks:
            x = f(x, c, seen)
        x = self.norm(x)
        return torch.cat([f(x[:, k]) for k, f in enumerate(self.leave)], -1) * tok[..., None]


def carry_loss(net: Carrier, start: Tensor, real: Tensor, tok: Tensor, spread: float) -> Tensor:
    """flow matching from the estimates `start` [B,M,D] to the real clips"""
    x0 = start + spread * sample_smooth_gp_noise(real.shape, device=real.device, ell=1.15)
    t = torch.rand(len(real), device=real.device)
    f = net((x0 + t[:, None, None] * (real - x0)) * tok[..., None], t, tok, start)
    w = torch.tensor(WEIGHT, device=real.device).repeat_interleave(real.shape[-1] // PARTS)
    return (((f.float() - (real - x0)).square() * w / w.mean()).mean(-1) * tok).sum() / tok.sum()


@torch.no_grad()
def carry(net: Carrier, start: Tensor, tok: Tensor, noise: Tensor, steps: int = 16, hold: float = 0.0) -> Tensor:
    """start [B,M,D] and noise of that shape -> real motion, with steps of second order that are short at both ends.
    hold > 0: what is slower than so many Hz in the streams of trunk and arms stays that of the start on the whole way, and the fast
    part and the hands are carried to go with it"""
    y = (start + noise).float() * tok[..., None]
    ts = [math.sin(math.pi / 2 * k / steps) ** 2 for k in range(steps + 1)]
    f = lambda y, t: net(y, torch.full(y.shape[:1], t, device=y.device), tok, start).float()  # noqa: E731
    arms = y.shape[-1] // 2
    for a, b in zip(ts[:-1], ts[1:]):
        v = f(y, a)
        y = y + (b - a) * (v if b == 1 else (v + f(y + (b - a) * v, b)) / 2)
        if hold:
            off = y[..., :arms] - start[..., :arms] - (1 - b) * noise[..., :arms]
            y = torch.cat([y[..., :arms] - slower(off, tok, hold, FPS / 4), y[..., arms:]], -1)
    return y


@torch.no_grad()
def own_ends(net: Carrier, starts: list[Tensor], spread: float, batch: int = 64, seed: int = 0) -> list[tuple[Tensor, Tensor]]:
    """the noised estimates and where the flow itself takes them. A flow that learns from these pairs, whose ways do not cross, takes a
    shorter and straighter way to the same motions (second rectification, Liu et al. 2023)"""
    dev = next(net.parameters()).device
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        torch.manual_seed(seed)
        order, out = sorted(range(len(starts)), key=lambda i: len(starts[i])), {}
        for q in (order[i : i + batch] for i in range(0, len(order), batch)):
            size = torch.tensor([len(starts[i]) for i in q], device=dev)
            x = pad_sequence([starts[i] for i in q], batch_first=True).to(dev).float()
            tok = torch.arange(x.shape[1], device=dev)[None] < size[:, None]
            noise = spread * sample_smooth_gp_noise(x.shape, device=dev, ell=1.15)
            y = carry(net, x, tok, noise)
            out |= {i: ((x[k, :n] + noise[k, :n]).cpu(), y[k, :n].cpu()) for k, (i, n) in enumerate(zip(q, size.tolist(), strict=True))}
    return [out[i] for i in range(len(starts))]


def slower(x: Tensor, tok: Tensor, hz: float, fps: float = FPS) -> Tensor:
    """what is slower than `hz` in x [B,T,D]: a Gaussian low-pass that halves the amplitude there"""
    m, s = tok[..., None].float(), math.sqrt(2 * math.log(2)) / (2 * math.pi * hz) * fps
    r = math.ceil(3 * s)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device) / s) ** 2)[None, None]
    up, down = (torch.nn.functional.conv1d(z.transpose(1, 2).flatten(0, 1)[:, None], k, padding=r).view(len(z), -1, z.shape[1]) for z in (x.float() * m, m))
    return (up / down.clamp_min(1e-6)).transpose(1, 2) * m


def bands(estimate: Tensor, carried: Tensor, mask: Tensor, slow: tuple[float, float, float]) -> Tensor:
    """poses [B,T,133] -> the carried motion, but what is slower than `slow` Hz in trunk + arms, fingers, face stays as estimated;
    0 = nothing stays"""
    out = carried.clone()
    for hz, u in zip(slow, (slice(0, 30), slice(30, 120), slice(120, 133)), strict=True):
        if hz:
            out[..., u] = carried[..., u] - slower(carried[..., u] - estimate[..., u], mask, hz)
    return out


def learn(pairs: list[tuple[Tensor, Tensor]], steps: int, seed: int = 0, batch: int = 64, lr: float = 3e-4, spread: float = 0.3, device: str = "cuda", log=print, aside: list[tuple[Tensor, Tensor]] = (), settle: bool = False, **shape) -> Carrier:
    """pairs of (estimate, real clip) [M,D] on one time line -> the flow with the running mean of its weights; `aside`: pairs of clips
    that neither the network nor the flow has learned from, their loss is printed, always with the same noise and times; settle: the
    learning rate falls to nothing over the run"""
    torch.manual_seed(seed)
    dev, rng = torch.device(device), np.random.default_rng(seed)
    net = Carrier(pairs[0][0].shape[-1], **shape).to(dev)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(0.9, 0.99), weight_decay=0.01)
    size, t0, seen = np.array([len(a) for a, _ in pairs]), time.monotonic(), []
    order, near = size.argsort(kind="stable"), 4 * batch  # clips of about one length
    aside = sorted(aside, key=lambda q: len(q[0]))

    def together(some: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor, Tensor]:
        tok = torch.arange(max(len(a) for a, _ in some), device=dev)[None] < torch.tensor([len(a) for a, _ in some], device=dev)[:, None]
        return *(pad_sequence([q[s] for q in some], batch_first=True).to(dev).float() for s in (0, 1)), tok

    @torch.no_grad()
    def left_out() -> float:
        mine = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(ema)
        net.eval()
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            torch.manual_seed(0)
            out = [float(carry_loss(net, *together(aside[i : i + batch]), spread)) for _ in range(4) for i in range(0, len(aside), batch)]
        net.load_state_dict(mine)
        net.train()
        return sum(out) / len(out)

    for it in range(1, steps + 1):
        k = int(rng.integers(0, max(1, len(order) - near + 1)))
        x, y, tok = together([pairs[i] for i in rng.choice(order[k : k + near], batch)])
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            loss = carry_loss(net, x, y, tok, spread)
        opt.param_groups[0]["lr"] = lr * min(1.0, it / 300) * ((1 + math.cos(math.pi * it / steps)) / 2 if settle else 1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for n, v in net.state_dict().items():
                ema[n].lerp_(v, 1 - min(0.998, it / (it + 10)))
        seen.append(loss.detach())
        if it % 1000 == 0 or it == steps:
            log(f"step {it} carry {torch.stack(seen).mean():.4f}" + (f" left out {left_out():.4f}" if aside else "") + f" ({time.monotonic() - t0:.0f} s)")
            seen = []
    net.load_state_dict(ema)
    return net.eval().requires_grad_(False)


def fit(path: str | Path, out: str | Path | None = None, corpus: str | None = None, clips: int = 0, steps: int = 4000, ask: str | float | None = "signed", calm: bool = False, slow: tuple[float, float, float] = (1.0, 0.0, 0.0),
        hold: bool = False, again: int = 0, seed: int = 0, device: str | None = None, **how) -> Path:
    """learns the transport for the network stored at `path` and stores both. ask, calm: how clear signs are asked for, in use and
    therefore here too; clips > 0: only so many training clips, drawn at random. The clips that the network was watched on while it
    learned stay out here too. again > 0: so many steps more for a second flow, which learns the ways that the first one takes; the
    first one may be stored at `path` already"""
    from .infer import Generator
    from .train import ROOT, atomic_save, hold_out

    g = Generator(path, device, corpus)
    device = g.dev.type
    if g.carrier is not None and not again:
        raise SystemExit(f"{path} has a transport already")
    s = torch.load(path, map_location="cpu", weights_only=True)
    d = torch.load(ROOT / f"v20/cache_caget/{g.corpus}/train.pt", map_location="cpu", weights_only=True)
    plan = json.loads(Path(str(s["args"]["plans"]).format(corpus=g.corpus)).read_text())["train"]
    left = set(hold_out(d["texts"], int(s["args"].get("watch", 0)), np.random.default_rng(0)).tolist())
    ids = [i for i, n in enumerate(d["names"]) if plan[n] and i not in left]
    if 0 < clips < len(ids):
        ids = np.random.default_rng(seed).choice(ids, clips, replace=False).tolist()
    ids = sorted(ids + [i for i in left if plan[d["names"][i]]], key=lambda i: len(d["y"][i]))
    p, t0 = [plan[d["names"][i]] for i in ids], time.monotonic()
    x = g([dict(text=d["texts"][i], name=d["names"][i]) for i in ids], [[w for w, *_ in q] for q in p], [np.array([z[1:] for z in q]).reshape(-1, 2) for q in p],
          [4 * len(d["y"][i]) for i in ids], sure=ask, calm=calm, latents=True)
    print(f"{len(ids)} estimates of training clips ({time.monotonic() - t0:.0f} s)", flush=True)
    pairs = {i: (v, d["y"][i]) for v, i in zip(x, ids, strict=True)}
    seen, aside = ([q for i, q in pairs.items() if (i in left) == z] for z in (False, True))
    spread = how.get("spread", 0.3)
    net = g.carrier or learn(seen, steps, seed, device=device, log=lambda q: print(q, flush=True), aside=aside, **how)
    if again:
        seen, aside = (own_ends(net, [x for x, _ in q], spread, seed=seed) if q else [] for q in (seen, aside))
        net = learn(seen, again, seed, device=device, log=lambda q: print("again", q, flush=True), aside=aside, **how | dict(spread=0.0))
    s["carrier"] = dict(shape=net.shape, net={k: v.cpu() for k, v in net.state_dict().items()}, spread=spread, slow=tuple(slow), hold=hold, ask=ask, calm=calm)
    out = Path(out or Path(path).with_name(Path(path).stem + "_carried.pt"))
    atomic_save(s, out)
    return out


if __name__ == "__main__":
    from .train import CORPORA

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=list(CORPORA))
    p.add_argument("run", help="name of a checkpoint of train.py; the result is <run>_carried, or --name")
    p.add_argument("--name")
    p.add_argument("--clips", type=int, default=0)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--ask", default="signed", help="how clear signs are asked for, as in infer.clearness; none = the network is not told")
    p.add_argument("--calm", action="store_true")
    p.add_argument("--slow", type=float, nargs=3, default=(1.0, 0.0, 0.0), help="Hz; trunk + arms, fingers, face")
    p.add_argument("--hold", action="store_true", help="the slow part of trunk and arms stays that of the estimate on the whole way, not only at its end")
    p.add_argument("--spread", type=float, default=0.3, help="noise on the estimate, where the flow starts")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--told", action="store_true", help="control: the flow also sees the estimate")
    p.add_argument("--settle", action="store_true", help="the learning rate falls to nothing over the run")
    p.add_argument("--again", type=int, default=0, help="steps of a second flow that learns the ways which the first one takes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("outputs/caf_improve/ckpt"))
    a = p.parse_args()
    ask = None if a.ask == "none" else a.ask if a.ask[0].isalpha() else float(a.ask)
    print(fit(a.out / a.corpus / f"{a.run}.pt", a.out / a.corpus / f"{a.name or a.run + '_carried'}.pt", a.corpus, a.clips, a.steps, ask, a.calm, a.slow, a.hold, a.again, a.seed, spread=a.spread, window=a.window, told=a.told, settle=a.settle))
