"""Pilot: motion from a time-aligned sign plan (gloss order + durations), regression or flow matching.

usage: g2m.py <corpus> <name> [--mode reg|flow] [--steps N] ...
Training conditions: gloss windows of the training clip, signer id (dropped 15 %).
Validation: gloss order from the reference (`gt`) or a plan file, durations predicted, total length from V23.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
from kit import DEV, ROOT, Scorer, fk_model, frames, joints, pack, save
from torch import nn
from torch.nn import functional as F


def rope(q, k, pos):
    d = q.shape[-1]
    w = 1.0 / (10000 ** (torch.arange(0, d, 2, device=q.device).float() / d))
    a = pos[:, None, :, None].float() * w
    c, s = a.cos(), a.sin()

    def rot(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)

    return rot(q), rot(k)


class Block(nn.Module):
    def __init__(self, d, heads=8, cond=0, drop=0.1):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=not cond), nn.LayerNorm(d, elementwise_affine=not cond)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.ad = nn.Linear(cond, 6 * d) if cond else None
        if cond:
            nn.init.zeros_(self.ad.weight)
            nn.init.zeros_(self.ad.bias)
        self.drop = drop

    def forward(self, x, mask, pos, c=None):
        b, n, d = x.shape
        s1, r1, g1, s2, r2, g2 = self.ad(c)[:, None].chunk(6, -1) if self.ad else (0, 0, 1, 0, 0, 1)
        if self.ad:
            g1, g2 = 1 + g1, 1 + g2
        y = self.n1(x) * (1 + r1) + s1
        q, k, v = self.qkv(y).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, k, pos)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None], dropout_p=self.drop if self.training else 0.0)
        x = x + g1 * F.dropout(self.o(y.transpose(1, 2).reshape(b, n, d)), self.drop, self.training)
        y = self.n2(x) * (1 + r2) + s2
        return x + g2 * F.dropout(self.ff(y), self.drop, self.training)


def tfeat(t, d=128):
    w = torch.exp(-math.log(10000) * torch.arange(d // 2, device=t.device) / (d // 2))
    a = 1000 * t[:, None] * w
    return torch.cat((a.cos(), a.sin()), -1)


class Plan2Motion(nn.Module):
    """gloss encoder -> duration head -> frame-aligned condition -> transformer over 2-frame steps"""

    def __init__(self, n_gloss, n_signer, d=512, layers=8, flow=False, drop=0.1, dim=133):
        super().__init__()
        self.flow, self.d = flow, d
        self.emb = nn.Embedding(n_gloss + 1, d)  # last = unknown / dropped
        self.sig = nn.Embedding(n_signer + 1, d)  # last = unknown
        self.enc = nn.ModuleList([Block(d, drop=drop) for _ in range(3)])
        self.dur = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.phase = nn.Sequential(nn.Linear(20, d), nn.GELU(), nn.Linear(d, d))
        self.inp = nn.Conv1d(dim, d, 5, padding=2) if flow else None
        self.stem = nn.Conv1d(d, d, 5, padding=2)
        self.down = nn.Conv1d(d, d, 4, 2, 1)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, cond=d, drop=drop) for _ in range(layers)])
        self.up = nn.ConvTranspose1d(d, d, 4, 2, 1)
        self.post = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, dim, 5, padding=2))
        nn.init.zeros_(self.post[-1].weight)
        nn.init.zeros_(self.post[-1].bias)

    def encode(self, g, gm, s):
        h = self.emb(g) + self.sig(s)[:, None]
        pos = torch.arange(g.shape[1], device=g.device)[None].expand(len(g), -1)
        for b in self.enc:
            h = b(h, gm, pos)
        return h, self.dur(h)[..., 0]

    @staticmethod
    def phases(a, e, t, idx):
        """a, e start / end of every window [B,K]; t frames [B,T]; idx window of every frame"""
        lo, hi = a.gather(1, idx).float(), e.gather(1, idx).float()
        n = (hi - lo).clamp_min(1)
        p = ((t + 0.5 - lo) / n).clamp(-0.5, 1.5)
        k = torch.arange(1, 5, device=p.device) * math.pi
        return torch.cat((p[..., None], (1 - p)[..., None], (t - lo)[..., None] / 25, (hi - t)[..., None] / 25, n[..., None].log() / 3, (p[..., None] * k).sin(), (p[..., None] * k).cos(), ((t - lo)[..., None] * k / 25).sin(), (n[..., None] * k / 100).cos()[..., :3]), -1)

    def forward(self, h, a, e, idx, fm, s, xt=None, t=None):
        b, n = idx.shape
        fr = torch.arange(n, device=idx.device)[None].expand(b, -1)
        z = h.gather(1, idx[..., None].expand(-1, -1, self.d)) + self.phase(self.phases(a, e, fr, idx))
        z = z.transpose(1, 2)
        if self.flow:
            z = z + self.inp(xt.transpose(1, 2))
        m = fm[:, None].float()
        skip = (z + F.gelu(self.stem(z * m))) * m
        y = self.down(skip).transpose(1, 2)
        c = self.sig(s) + (self.time(tfeat(t)) if self.flow else 0)
        m2 = F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0
        pos = torch.arange(y.shape[1], device=y.device)[None].expand(b, -1)
        for k in self.blocks:
            y = k(y, m2[:, : y.shape[1]], pos, c)
        y = self.up(y.transpose(1, 2))[..., :n] + skip
        return self.post(y).transpose(1, 2)


class Data:
    def __init__(self, c, vocab=None, signers=None):
        d = pack(c)
        self.d = d
        self.keep = [i for i, w in enumerate(d["windows"]) if w]
        n = np.diff(d["off"])  # the still parts before the first and after the last sign are plan items too
        d["windows"] = [[("<s>", 0, w[0][1])] + w + [("</s>", w[-1][2], int(k))] if w else w for w, k in zip(d["windows"], n)]
        self.vocab = vocab or sorted({g for w in d["windows"] for g, *_ in w})
        self.ix = {g: k for k, g in enumerate(self.vocab)}
        self.signers = signers or sorted(set(d["signer"]))
        self.si = {s: k for k, s in enumerate(self.signers)}
        self.X, self.body, self.hands, self.ok = (d[k].to(DEV) for k in ("X", "body", "hands", "ok"))
        self.off = d["off"]
        self.len = np.diff(self.off)

    def tables(self):
        """windows of every clip as padded tensors, so that batches are cut on the GPU without Python loops"""
        W, U = self.d["windows"], len(self.vocab)
        self.count = np.array([len(w) for w in W])
        K = int(self.count.max())
        G, A, E = np.full((len(W), K), U), np.full((len(W), K), 1e7), np.zeros(len(W))
        for i, w in enumerate(W):
            if w:
                G[i, : len(w)], A[i, : len(w)], E[i] = [self.ix.get(q[0], U) for q in w], [q[1] for q in w], w[-1][2]
        self.G, self.A, self.E = torch.as_tensor(G).to(DEV), torch.as_tensor(A).to(DEV), torch.as_tensor(E).to(DEV)
        self.S = torch.tensor([self.si[q] for q in self.d["signer"]], device=DEV)
        self.offT, self.lenT = torch.as_tensor(np.asarray(self.off[:-1])).to(DEV), torch.as_tensor(self.len.astype(np.float64)).to(DEV)

    splice = 0.0  # share of training clips whose tail comes from another clip of the same signer, cut between signs

    def batch(self, ids, rng, stretch=0.15):
        """pads to a multiple of 4; random time stretch; first / last window extended to the clip ends"""
        if not hasattr(self, "G"):
            self.tables()
            by = {}
            for i in self.keep:
                by.setdefault(self.d["signer"][i], []).append(i)
            self.mates = {k: np.array(v) for k, v in by.items()}
        ids, W = np.asarray(ids), self.d["windows"]
        B = len(ids)
        head, tail, cut = self.len[ids].astype(np.int64), np.zeros(B, np.int64), []  # frames of the clip itself, start in the donor
        donor, full = ids.copy(), self.len[ids].astype(np.int64)
        G, A, E, cnt = self.G[torch.as_tensor(ids).to(DEV)], self.A[torch.as_tensor(ids).to(DEV)], self.E[torch.as_tensor(ids).to(DEV)], self.count[ids].copy()
        for b in np.flatnonzero(rng.random(B) < self.splice) if self.splice else ():
            i, j = ids[b], int(rng.choice(self.mates[self.d["signer"][ids[b]]]))
            if i == j or len(W[i]) < 4 or len(W[j]) < 4:
                continue
            k, m = int(rng.integers(2, len(W[i]) - 1)), int(rng.integers(2, len(W[j]) - 1))
            u, v = W[i][k][1], W[j][m][1]
            n, z = u + self.len[j] - v, k + len(W[j]) - m
            if not 40 <= n <= 400 or z > G.shape[1]:
                continue
            G[b, k:z], A[b, k:z], E[b] = self.G[j, m : len(W[j])], self.A[j, m : len(W[j])] - v + u, float(n)
            G[b, z:], A[b, z:] = len(self.vocab), 1e7
            head[b], tail[b], donor[b], full[b], cnt[b] = u, v, j, n, z
            cut.append(b)
        m = np.clip(np.round(full * np.exp(rng.uniform(-stretch, stretch, B))), 32, 480).astype(int)
        T, K = (int(m.max()) + 3) // 4 * 4, int(cnt.max())
        n, L, cntT = torch.as_tensor(m).to(DEV), torch.as_tensor(full.astype(np.float64)).to(DEV), torch.as_tensor(cnt).to(DEV)
        r = (n / L)[:, None]
        g, gm = G[:, :K], torch.arange(K, device=DEV)[None] < cntT[:, None]
        a = (A[:, :K] * r).round()
        e = torch.cat((a[:, 1:], a[:, -1:]), 1)
        e = e.scatter(1, cntT[:, None] - 1, (E[:, None] * r).round())
        e = torch.maximum(e, a + 1)
        fr = torch.arange(T, device=DEV)[None].expand(B, -1)
        fm = fr < n[:, None]
        idx = torch.searchsorted(a.contiguous(), fr.double().contiguous(), right=True) - 1
        idx = torch.minimum(idx.clamp_min(0), cntT[:, None] - 1) * fm
        t = fr * ((L - 1) / (n - 1).clamp_min(1))[:, None]
        f = torch.minimum(t.floor(), (L[:, None] - 2).clamp_min(0))
        w = ((t - f) * fm).float()
        own, hd, dn = self.offT[torch.as_tensor(ids).to(DEV)][:, None], torch.as_tensor(head).to(DEV)[:, None], (self.offT[torch.as_tensor(donor).to(DEV)] + torch.as_tensor(tail).to(DEV))[:, None]

        def at(u):
            return torch.where(u < hd, own + u, dn + u - hd) * fm

        src, nxt = at(f.long()), at((f.long() + 1))
        nxt = nxt.clamp_max(len(self.X) - 1)

        def take(z):
            q = w.view(*w.shape, *[1] * (z.dim() - 1))
            y = (1 - q) * z[src] + q * z[nxt]
            for b in cut:  # short straight transition where the two clips meet
                c = int(round(head[b] * m[b] / full[b]))
                lo, hi = max(c - 4, 0), min(c + 4, m[b] - 1)
                k = torch.linspace(0, 1, hi - lo + 1, device=DEV).view(-1, *[1] * (z.dim() - 1))
                y[b, lo : hi + 1] = (1 - k) * y[b, lo] + k * y[b, hi]
            return y

        return dict(g=g, a=(a * gm).long(), e=(e * gm).long(), gm=gm, idx=idx, fm=fm, s=self.S[torch.as_tensor(ids).to(DEV)], x=take(self.X), body=take(self.body), hands=take(self.hands), ok=self.ok[src], cut=cut)


def layout(durs, totals, K):
    """scale predicted durations to the requested clip length; returns windows and frame index"""
    B, T = len(totals), (max(totals) + 3) // 4 * 4
    a, e = torch.zeros(B, K, dtype=torch.long), torch.zeros(B, K, dtype=torch.long)
    idx, fm = torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, dtype=torch.bool)
    for b, (d, n) in enumerate(zip(durs, totals)):
        c = np.round(np.r_[0, np.cumsum(d)] * n / np.sum(d)).astype(int)
        for k in range(len(d)):
            a[b, k], e[b, k] = int(c[k]), max(int(c[k + 1]), int(c[k]) + 1)
        idx[b, :n] = torch.as_tensor(np.clip(np.searchsorted(c[:-1], np.arange(n), "right") - 1, 0, len(d) - 1))
        fm[b, :n] = True
    return [z.to(DEV) for z in (a, e, idx, fm)]


@torch.no_grad()
def generate(net, data, plans, totals, signer=None, steps=12, cfg=1.0, seed=0, bs=64, noise=1.0):
    net.eval()
    U, out = len(data.vocab), []
    s0 = len(data.signers) if signer is None else signer
    gen = torch.Generator(DEV).manual_seed(seed)
    for q in range(0, len(plans), bs):
        P, N = [["<s>"] + list(p) + ["</s>"] for p in plans[q : q + bs]], totals[q : q + bs]
        K = max(map(len, P))
        g = torch.full((len(P), K), U)
        gm = torch.zeros(len(P), K, dtype=torch.bool)
        for b, p in enumerate(P):
            g[b, : len(p)] = torch.tensor([data.ix.get(z, U) for z in p])
            gm[b, : len(p)] = True
        g, gm = g.to(DEV), gm.to(DEV)
        s = torch.full((len(P),), s0, device=DEV)
        with torch.autocast("cuda", torch.bfloat16):
            h, ld = net.encode(g, gm, s)
        durs = [ld[b, : len(p)].float().exp().cpu().numpy() for b, p in enumerate(P)]
        a, e, idx, fm = layout(durs, N, K)
        with torch.autocast("cuda", torch.bfloat16):
            if net.flow:
                if cfg != 1:
                    h0, _ = net.encode(torch.full_like(g, U), gm, s)
                x = noise * torch.randn(len(P), idx.shape[1], 133, device=DEV, generator=gen)
                ts = torch.linspace(0, 1, steps + 1, device=DEV)
                for i in range(steps):
                    t = ts[i].expand(len(P))
                    x1 = net(h, a, e, idx, fm, s, x, t).float()
                    if cfg != 1:
                        x0 = net(h0, a, e, idx, fm, s, x, t).float()
                        x1 = x0 + cfg * (x1 - x0)
                    x = x + (ts[i + 1] - ts[i]) * (x1 - x) / (1 - ts[i]) if i < steps - 1 else x1
            else:
                x = net(h, a, e, idx, fm, s).float()
        out += [x[b, :n].cpu().numpy() for b, n in enumerate(N)]
    net.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--mode", default="reg")
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--every", type=int, default=4000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--fk", type=float, default=1.0)
    p.add_argument("--vel", type=float, default=1.0)
    p.add_argument("--unk", type=float, default=0.05)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--plan", default=None)
    A = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(0)
    data, fk = Data(A.corpus), fk_model()
    net = Plan2Motion(len(data.vocab), len(data.signers), A.d, A.layers, A.mode == "flow", A.drop).to(DEV)
    ema = Plan2Motion(len(data.vocab), len(data.signers), A.d, A.layers, A.mode == "flow", A.drop).to(DEV)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), A.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, i / 500) * 0.5 * (1 + math.cos(math.pi * min(1, i / A.steps))) + 1e-3)
    S = Scorer(A.corpus, fk)
    total = frames(A.corpus)
    plans = {"gt": S.gloss}
    if A.plan:
        q = json.load(open(A.plan))
        plans["pred"] = [q[str(i)] for i in range(len(S.gloss))]
    print("params M", sum(q.numel() for q in net.parameters()) / 1e6, "vocab", len(data.vocab), "signers", data.signers, flush=True)
    keep = np.array(data.keep)
    U, V = len(data.vocab), len(data.signers)
    t0, log = time.time(), []
    pool = []
    for it in range(1, A.steps + 1):
        if not pool:  # length-sorted batches in random order
            o = rng.permutation(keep)
            o = o[np.argsort(data.len[o] + rng.uniform(-12, 12, len(o)))]
            pool = [o[s : s + A.bs] for s in range(0, len(o) - A.bs + 1, A.bs)]
            pool = [pool[k] for k in rng.permutation(len(pool))]
        B = data.batch(pool.pop(), rng)
        g = torch.where(torch.rand(B["g"].shape, device=DEV) < A.unk, U, B["g"])
        if A.mode == "flow":
            g = torch.where(torch.rand(len(g), 1, device=DEV) < 0.1, U, g)
        s = torch.where(torch.rand(len(g), device=DEV) < 0.15, V, B["s"])
        with torch.autocast("cuda", torch.bfloat16):
            h, ld = net.encode(g, B["gm"], s)
            if A.mode == "flow":
                t = torch.rand(len(g), device=DEV) if it % 2 else torch.sigmoid(torch.randn(len(g), device=DEV))
                z = torch.randn_like(B["x"])
                xt = (1 - t[:, None, None]) * z + t[:, None, None] * B["x"]
                y = net(h, B["a"], B["e"], B["idx"], B["fm"], s, xt, t)
            else:
                y = net(h, B["a"], B["e"], B["idx"], B["fm"], s)
        y, ld = y.float(), ld.float()
        m = B["fm"].float()
        hm = m[..., None] * B["ok"].float()  # frames without a fitted hand carry no hand loss
        n = m.sum()
        dx = F.smooth_l1_loss(y, B["x"], beta=0.5, reduction="none")
        pose = ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1)) * m).sum() / n + ((dx[..., 30:120].view(*m.shape, 2, 45).mean(-1)) * hm).sum() / hm.sum()
        body, hands = joints(fk, y)
        jb = (body - B["body"]).norm(dim=-1).mean(-1)
        jh = (hands - B["hands"]).norm(dim=-1).mean(-1)
        geo = 10 * ((jb * m).sum() / n + (jh * hm).sum() / hm.sum())
        m1 = m[:, 1:] * m[:, :-1]
        vb = ((body[:, 1:] - body[:, :-1]) - (B["body"][:, 1:] - B["body"][:, :-1])).norm(dim=-1).mean(-1)
        vh = ((hands[:, 1:] - hands[:, :-1]) - (B["hands"][:, 1:] - B["hands"][:, :-1])).norm(dim=-1).mean(-1)
        vel = 10 * ((vb * m1).sum() / m1.sum() + (vh * hm[:, 1:] * hm[:, :-1]).sum() / (hm[:, 1:] * hm[:, :-1]).sum())
        gm = B["gm"].float()
        ldt = (B["e"] - B["a"]).clamp_min(1).float().log()
        dur = (F.smooth_l1_loss(ld, ldt, reduction="none") * gm).sum() / gm.sum()
        loss = pose + A.fk * geo + A.vel * vel + 0.2 * dur
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            r = min(0.999, (1 + it) / (10 + it))
            for u, v in zip(ema.parameters(), net.parameters()):
                u.lerp_(v, 1 - r)
        log.append(torch.stack((pose, geo, vel, dur, gn)).detach())
        if it % 500 == 0:
            q = torch.stack(log).mean(0).tolist()
            log = []
            print(it, "pose %.3f geo %.3f vel %.3f dur %.3f gn %.2f" % tuple(q), f"{it / (time.time() - t0):.1f} it/s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if it % A.every == 0 or it == A.steps:
            for k, pl in plans.items():
                p = generate(ema, data, pl, total, cfg=A.cfg)
                S(f"{A.name}_{k}", p, dict(step=it))
                save(f"{A.corpus}_{A.name}_{k}", p)
    torch.save(dict(state=ema.state_dict(), vocab=data.vocab, signers=data.signers, args=vars(A)), ROOT / "ckpt" / f"{A.corpus}_{A.name}.pt")
    # signer choice on the final model
    for s in range(len(data.signers)):
        S(f"{A.name}_gt_{data.signers[s]}", generate(ema, data, plans["gt"], total, signer=s, cfg=A.cfg), dict(step=A.steps))


if __name__ == "__main__":
    main()
