"""Pilot: a flow-matching refiner on top of the plan-to-motion regressor.

The regressor (frozen checkpoint) decides content and timing. The reference clip is warped smoothly onto its
time line, and the flow starts from  regressor + tau * sigma * noise  and predicts the clean motion, so it only has
to restore what averaging removed: amplitude, sharp handshapes, natural speed.
usage: g2m3.py <corpus> <name> --base <regressor ckpt name> [options]
"""

import argparse
import math
import time

import numpy as np
import torch
from g2m import Data
from g2m2 import Net, layout, match, val_plan
from kit import DEV, ROOT, Scorer, fk_model, frames, joints, save
from torch import nn
from torch.nn import functional as F


class Refiner(Net):
    def __init__(self, n_gloss, n_signer, d=512, layers=8, drop=0.1, dim=133):
        super().__init__(n_gloss, n_signer, d, layers, True, drop, dim)
        self.inp = nn.Conv1d(2 * dim, d, 5, padding=2)

    def forward(self, h, a, e, idx, fm, s, xt, mu, t):
        return mu + super().forward(h, a, e, idx, fm, s, torch.cat((xt, mu), -1), t)


def load_base(c, name):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    net = Net(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], False, 0.0).to(DEV)
    net.load_state_dict(st["state"], strict=False)
    return net.eval().requires_grad_(False), st


def warp(B, mu_body, mu_hands, width=9):
    """smooth monotone map from the regressor's frames to reference frames; returns fractional indices [B,T]"""
    i, j, w = match(mu_body, mu_hands, B)
    n, T = B["fm"].sum(1), B["fm"].shape[1]
    s = torch.zeros(len(n), T, device=DEV).scatter_add_(1, i, j.float() * w)
    k = torch.zeros(len(n), T, device=DEV).scatter_add_(1, i, w)
    f = s / k.clamp_min(1)
    fr = torch.arange(T, device=DEV)[None].float()
    f = torch.where(B["fm"], f, fr)
    d = (f - fr)[:, None]  # smooth the shift, not the index, so that the ends stay in place
    d = F.pad(d, (width // 2, width // 2), mode="replicate").unfold(2, width, 1).mean(-1)[:, 0]
    f = torch.cummax(fr + d, 1).values
    return torch.minimum(f.clamp_min(0), (n[:, None] - 1).float())


def sample_at(x, f):
    lo = f.floor().long()
    hi = (lo + 1).clamp_max(x.shape[1] - 1)
    r = (f - lo).view(*f.shape, *[1] * (x.dim() - 2))

    def g(i):
        return x.gather(1, i.view(*i.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))

    return (1 - r) * g(lo) + r * g(hi)


@torch.no_grad()
def generate(net, base, sigma, data, plans, totals, signer=None, tau=1.0, steps=6, seed=0, bs=64, base_signer=None):
    net.eval()
    U, V, out = len(data.vocab), len(data.signers), []
    gen = torch.Generator(DEV).manual_seed(seed)
    for q in range(0, len(plans), bs):
        P, N = plans[q : q + bs], totals[q : q + bs]
        K = max(len(p) for p, _ in P) + 2
        g = torch.full((len(P), K), U)
        gm, cf = torch.zeros(len(P), K, dtype=torch.bool), torch.ones(len(P), K)
        for b, (p, c) in enumerate(P):
            g[b, : len(p) + 2] = torch.tensor([data.ix["<s>"]] + [data.ix.get(z, U) for z in p] + [data.ix["</s>"]])
            gm[b, : len(p) + 2] = True
            if c:
                cf[b, 1 : len(p) + 1] = torch.tensor(c)
        g, gm, cf = g.to(DEV), gm.to(DEV), cf.to(DEV)
        n = torch.tensor(N, device=DEV)
        s0 = torch.full((len(P),), V if base_signer is None else base_signer, device=DEV)
        s1 = torch.full((len(P),), V if signer is None else signer, device=DEV)
        with torch.autocast("cuda", torch.bfloat16):
            h, ld = base.encode(g, gm, s0, cf)
            L = layout(ld, gm, n, (max(N) + 3) // 4 * 4)
            mu = base(h, *L, s0).float()
            h, _ = net.encode(g, gm, s1, cf)
            x = mu + tau * sigma * torch.randn(mu.shape, device=DEV, generator=gen)
            ts = torch.linspace(0, 1, steps + 1, device=DEV)
            for i in range(steps):
                x1 = net(h, *L, s1, x, mu, ts[i].expand(len(P))).float()
                x = x + (ts[i + 1] - ts[i]) * (x1 - x) / (1 - ts[i]) if i < steps - 1 else x1
        out += [x[b, :k].cpu().numpy() for b, k in enumerate(N)]
    net.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--base", required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--every", type=int, default=2500)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--geo", type=float, default=1.0)
    p.add_argument("--vel", type=float, default=1.0)
    p.add_argument("--plan", default="mbart")
    A = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(0)
    base, st = load_base(A.corpus, A.base)
    data, fk = Data(A.corpus, st["vocab"], st["signers"]), fk_model()
    U, V = len(data.vocab), len(data.signers)
    net, ema = (Refiner(U, V, st["args"]["d"], A.layers).to(DEV) for _ in range(2))
    own = net.state_dict()
    net.load_state_dict({k: v for k, v in st["state"].items() if k in own and v.shape == own[k].shape and not k.startswith("post.3")}, strict=False)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), A.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    S, total = Scorer(A.corpus, fk), frames(A.corpus)
    plans = dict(gt=[(g, None) for g in S.gloss], pred=val_plan(A.corpus, A.plan))
    keep, pool, log, t0 = np.array(data.keep), [], [], time.time()

    def prepare(B):
        s0 = torch.where(torch.rand(len(B["s"]), device=DEV) < 0.5, V, B["s"])
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            h, _ = base.encode(B["g"], B["gm"], s0, torch.ones_like(B["g"], dtype=torch.float32))
            mu = base(h, B["a"], B["e"], B["idx"], B["fm"], s0).float()
        with torch.no_grad():
            f = warp(B, *joints(fk, mu))
            y = {k: sample_at(B[k], f) for k in ("x", "body", "hands")}
            y["ok"] = sample_at(B["ok"].float(), f) > 0.99
        return mu, y

    v = n = 0.0  # residual spread per dimension
    for _ in range(40):
        B = data.batch(rng.choice(keep, A.bs), rng)
        mu, y = prepare(B)
        m = B["fm"][..., None] * F.pad(y["ok"].float().repeat_interleave(45, 2), (30, 13), value=1.0)
        v, n = v + ((y["x"] - mu) ** 2 * m).sum((0, 1)), n + m.sum((0, 1))
    sigma = (v / n).sqrt().clamp(0.05, 1.5)
    print("residual spread body %.2f hands %.2f face %.2f" % (sigma[:30].mean(), sigma[30:120].mean(), sigma[120:].mean()), flush=True)
    for it in range(1, A.steps + 1):
        for q in opt.param_groups:
            q["lr"] = A.lr * min(1, it / 500) * (0.5 * (1 + math.cos(math.pi * it / A.steps)) + 1e-3)
        if not pool:
            o = rng.permutation(keep)
            o = o[np.argsort(data.len[o] + rng.uniform(-12, 12, len(o)))]
            pool = [o[s : s + A.bs] for s in range(0, len(o) - A.bs + 1, A.bs)]
            pool = [pool[k] for k in rng.permutation(len(pool))]
        B = data.batch(pool.pop(), rng)
        mu, y = prepare(B)
        t = torch.rand(len(mu), device=DEV) if it % 2 else torch.sigmoid(torch.randn(len(mu), device=DEV))
        x0 = mu + sigma * torch.randn_like(mu)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * y["x"]
        g = torch.where(torch.rand(B["g"].shape, device=DEV) < 0.05, U, B["g"])
        s = torch.where(torch.rand(len(g), device=DEV) < 0.2, V, B["s"])
        with torch.autocast("cuda", torch.bfloat16):
            h, _ = net.encode(g, B["gm"], s, torch.ones_like(g, dtype=torch.float32))
            x1 = net(h, B["a"], B["e"], B["idx"], B["fm"], s, xt, mu, t)
        x1 = x1.float()
        m = B["fm"].float()
        ok = y["ok"].float()
        w = m / m.sum()
        dx = F.smooth_l1_loss(x1 / sigma, y["x"] / sigma, beta=0.5, reduction="none")
        pose = ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1) + (dx[..., 30:120].view(*m.shape, 2, 45).mean(-1) * ok).mean(-1)) * w).sum()
        body, hands = joints(fk, x1)
        geo = 10 * (((body - y["body"]).norm(dim=-1).mean(-1) + ((hands - y["hands"]).norm(dim=-1).mean(-1) * ok).mean(-1)) * w).sum()
        w1 = w[:, 1:] * m[:, :-1]

        def d(z):
            return z[:, 1:] - z[:, :-1]

        vel = 10 * (((d(body) - d(y["body"])).norm(dim=-1).mean(-1) + ((d(hands) - d(y["hands"])).norm(dim=-1).mean(-1) * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w1).sum()
        loss = pose + A.geo * geo + A.vel * vel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            r = min(0.999, (1 + it) / (10 + it))
            for u, q in zip(ema.parameters(), net.parameters()):
                u.lerp_(q, 1 - r)
        log.append(torch.stack((pose, geo, vel, gn)).detach())
        if it % 500 == 0:
            print(it, "pose %.3f geo %.3f vel %.3f gn %.2f" % tuple(torch.stack(log).mean(0).tolist()), f"{it / (time.time() - t0):.1f} it/s", flush=True)
            log = []
        if it % A.every == 0 or it == A.steps:
            for k, tau in (("gt", 1.0), ("pred", 1.0), ("pred", 0.5), ("pred", 0.0)):
                q = generate(ema, base, sigma, data, plans[k], total, tau=tau)
                S(f"{A.name}_{k}_tau{tau}", q, dict(step=it))
                save(f"{A.corpus}_{A.name}_{k}_tau{tau}", q)
    torch.save(dict(state=ema.state_dict(), sigma=sigma, base=A.base, vocab=data.vocab, signers=data.signers, args=vars(A) | dict(d=st["args"]["d"])), ROOT / "ckpt" / f"{A.corpus}_{A.name}.pt")
    for k in range(V):
        S(f"{A.name}_pred_tau0.5_{data.signers[k]}", generate(ema, base, sigma, data, plans["pred"], total, signer=k, tau=0.5))


if __name__ == "__main__":
    main()
