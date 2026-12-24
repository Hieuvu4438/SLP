"""Plan-to-motion pilot, second version.

New against g2m.py
  --align      the target is compared along the DTW path of body + both hands, so timing jitter between
               training clips is not averaged into slow, small movement
  --pmix P     share of training clips that use the plan a held-out translation model predicts for them
               (errors as at test time) instead of the annotated one; durations are then the model's own
  --init NAME  start from another pilot checkpoint
usage: g2m2.py <corpus> <name> [options]
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from g2m import Data, Plan2Motion
from kit import DEV, ROOT, Scorer, fk_model, frames, joints, save
from torch import nn
from torch.nn import functional as F

from methods.chereme_anchor_flow.objectives import _fast_dtw_path

POOL = ThreadPoolExecutor(6)


class Net(Plan2Motion):
    """adds the confidence of the translation model as an input of every plan item"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.conf = nn.Sequential(nn.Linear(2, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        nn.init.zeros_(self.conf[-1].weight)
        nn.init.zeros_(self.conf[-1].bias)

    def encode(self, g, gm, s, conf=None):
        h = self.emb(g) + self.sig(s)[:, None]
        if conf is not None:
            h = h + self.conf(torch.stack((conf, conf.clamp_min(1e-3).log() / 3), -1))
        pos = torch.arange(g.shape[1], device=g.device)[None].expand(len(g), -1)
        for b in self.enc:
            h = b(h, gm, pos)
        return h, self.dur(h)[..., 0]


def layout(ld, gm, n, T):
    """predicted log-durations scaled to n frames -> window starts, ends and the window of every frame"""
    d = ld.float().exp() * gm
    e = (d.cumsum(1) / d.sum(1, keepdim=True) * n[:, None]).round().long()
    a = torch.cat((torch.zeros_like(e[:, :1]), e[:, :-1]), 1)
    e = torch.maximum(e, a + 1)
    fr = torch.arange(T, device=ld.device)[None].expand(len(n), -1).contiguous()
    idx = torch.searchsorted(a.masked_fill(~gm, 10**6).contiguous(), fr, right=True) - 1
    return a, e, torch.minimum(idx.clamp_min(0), gm.sum(1, keepdim=True) - 1), fr < n[:, None]


def paths(cost, n, m):
    c = cost.float().cpu().numpy().astype(np.float64)
    r = list(POOL.map(lambda b: _fast_dtw_path(np.ascontiguousarray(c[b, : n[b], : m[b]])), range(len(c))))
    k = max(len(p) for p, _ in r)
    i, j, w = np.zeros((len(r), k), np.int64), np.zeros((len(r), k), np.int64), np.zeros((len(r), k), np.float32)
    for b, (p, q) in enumerate(r):
        i[b, : len(p)], j[b, : len(q)], w[b, : len(p)] = p, q, 1
    return [torch.from_numpy(z).to(DEV) for z in (i, j, w)]


def pick(x, i):
    return x.gather(1, i.view(*i.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))


def match(body, hands, B):
    """DTW path between generated and reference frames on body + mean of the hands"""
    with torch.no_grad():
        c = 0
        for x, y, w in ((body, B["body"], 1.0), (hands[:, :, 0], B["hands"][:, :, 0], 0.5), (hands[:, :, 1], B["hands"][:, :, 1], 0.5)):
            q = torch.stack([torch.cdist(x[:, :, k].float(), y[:, :, k].float()) for k in range(x.shape[2])]).mean(0)
            if w != 1:
                s = 0 if x is hands[:, :, 0] else 1
                q = q * B["ok"][:, None, :, s].float()
            c = c + w * q
    n = B["fm"].sum(1).tolist()
    return paths(c, n, n)


def losses(fk, y, B, align):
    body, hands = joints(fk, y)
    m = B["fm"].float()
    T = m.sum(1)
    if align:
        i, j, w = match(body, hands, B)
    else:
        i = torch.arange(y.shape[1], device=DEV)[None].expand(len(y), -1)
        j, w = i, m
    w = w / T[:, None] / len(y)  # every clip counts the same; longer paths cost more, as in the metric
    ok = pick(B["ok"].float(), j)
    dx = F.smooth_l1_loss(pick(y, i), pick(B["x"], j), beta=0.5, reduction="none")
    pose = ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1) + (dx[..., 30:120].view(*w.shape, 2, 45).mean(-1) * ok).mean(-1)) * w).sum()
    pb, ph, gb, gh = pick(body, i), pick(hands, i), pick(B["body"], j), pick(B["hands"], j)
    geo = 10 * (((pb - gb).norm(dim=-1).mean(-1) + ((ph - gh).norm(dim=-1).mean(-1) * ok).mean(-1)) * w).sum()

    def d(z):
        return F.pad(z[:, 1:] - z[:, :-1], (0, 0) * (z.dim() - 2) + (0, 1))

    vb = (pick(d(body), i) - pick(d(B["body"]), j)).norm(dim=-1).mean(-1)
    okv = ok * pick(F.pad(B["ok"][:, 1:].float(), (0, 0, 0, 1)), j)
    vh = ((pick(d(hands), i) - pick(d(B["hands"]), j)).norm(dim=-1).mean(-1) * okv).mean(-1)
    vel = 10 * ((vb + vh) * w * (j < (T[:, None] - 1))).sum()
    return pose, geo, vel


@torch.no_grad()
def generate(net, data, plans, totals, signer=None, bs=64, gain=1.0):
    """plans: list of (glosses, confidences or None)"""
    net.eval()
    U, out = len(data.vocab), []
    s0 = len(data.signers) if signer is None else signer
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
        s, n = torch.full((len(P),), s0, device=DEV), torch.tensor(N, device=DEV)
        T = (max(N) + 3) // 4 * 4
        with torch.autocast("cuda", torch.bfloat16):
            h, ld = net.encode(g, gm, s, cf)
            L = layout(ld, gm, n, T)
            x = net(h, *L, s).float()
            if gain != 1:
                u = torch.where(torch.isin(g, torch.tensor([data.ix["<s>"], data.ix["</s>"]], device=DEV)), g, U)
                h0, _ = net.encode(u, gm, s, cf)
                x0 = net(h0, *L, s).float()
                x = x0 + gain * (x - x0)
        out += [x[b, :k].cpu().numpy() for b, k in enumerate(N)]
    net.train()
    return out


def val_plan(c, name):
    """validation plan with the confidence of every gloss when it was stored"""
    q = json.load(open(ROOT / "plan" / f"{c}_{name}.json"))
    return [(q[str(i)], None) for i in range(len(q))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--every", type=int, default=2000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--vel", type=float, default=1.0)
    p.add_argument("--pose", type=float, default=1.0)
    p.add_argument("--unk", type=float, default=0.05)
    p.add_argument("--align", action="store_true")
    p.add_argument("--pmix", type=float, default=0.0)
    p.add_argument("--init", default=None)
    p.add_argument("--plan", default="mbart")
    A = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(0)
    data, fk = Data(A.corpus), fk_model()
    U, V = len(data.vocab), len(data.signers)
    net, ema = (Net(U, V, A.d, A.layers, False, A.drop).to(DEV) for _ in range(2))
    if A.init:
        st = torch.load(ROOT / "ckpt" / f"{A.corpus}_{A.init}.pt", weights_only=False)
        assert st["vocab"] == data.vocab
        print("missing", net.load_state_dict(st["state"], strict=False).missing_keys)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), A.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    S, total = Scorer(A.corpus, fk), frames(A.corpus)
    cv = {int(k): v for k, v in json.load(open(ROOT / "plan" / f"{A.corpus}_cv_train.json")).items()} if A.pmix else {}
    plans = dict(gt=[(g, None) for g in S.gloss], pred=val_plan(A.corpus, A.plan))
    keep = np.array(data.keep)
    t0, log, pool = time.time(), [], []
    for it in range(1, A.steps + 1):
        for q in opt.param_groups:
            q["lr"] = A.lr * min(1, it / 500) * (0.5 * (1 + math.cos(math.pi * it / A.steps)) + 1e-3)
        if not pool:
            o = rng.permutation(keep)
            o = o[np.argsort(data.len[o] + rng.uniform(-12, 12, len(o)))]
            pool = [o[s : s + A.bs] for s in range(0, len(o) - A.bs + 1, A.bs)]
            pool = [pool[k] for k in rng.permutation(len(pool))]
        ids = pool.pop()
        B = data.batch(ids, rng)
        g, gm, conf = B["g"], B["gm"], torch.ones_like(B["g"], dtype=torch.float32)
        own = torch.zeros(len(ids), dtype=torch.bool, device=DEV)
        if A.pmix:
            K = g.shape[1]
            for b, i in enumerate(ids):
                w, c = cv.get(int(i), ([], []))
                if w and len(w) + 2 <= K + 8 and rng.random() < A.pmix:
                    k = len(w) + 2
                    if k > g.shape[1]:
                        e = k - g.shape[1]
                        g, gm, conf = F.pad(g, (0, e), value=U), F.pad(gm, (0, e)), F.pad(conf, (0, e), value=1.0)
                        B["a"], B["e"] = F.pad(B["a"], (0, e)), F.pad(B["e"], (0, e))
                    g[b], gm[b], conf[b], own[b] = U, False, 1.0, True
                    g[b, :k] = torch.tensor([data.ix["<s>"]] + [data.ix.get(z, U) for z in w] + [data.ix["</s>"]], device=DEV)
                    gm[b, :k] = True
                    conf[b, 1 : k - 1] = torch.tensor(c, device=DEV)
        g = torch.where(torch.rand(g.shape, device=DEV) < A.unk, U, g)
        s = torch.where(torch.rand(len(g), device=DEV) < 0.15, V, B["s"])
        with torch.autocast("cuda", torch.bfloat16):
            h, ld = net.encode(g, gm, s, conf)
            a, e, idx = B["a"], B["e"], B["idx"]
            if A.pmix:
                a1, e1, i1, _ = layout(ld.detach(), gm, B["fm"].sum(1), idx.shape[1])
                a, e, idx = (torch.where(own[:, None], u, v) for u, v in ((a1, a), (e1, e), (i1, idx)))
            y = net(h, a, e, idx, B["fm"], s)
        pose, geo, vel = losses(fk, y.float(), B, A.align)
        gmf = (gm & ~own[:, None]).float()
        ldt = (B["e"] - B["a"]).clamp_min(1).float().log()
        dur = (F.smooth_l1_loss(ld.float(), ldt, reduction="none") * gmf).sum() / gmf.sum().clamp_min(1)
        loss = A.pose * pose + geo + A.vel * vel + 0.2 * dur
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            r = min(0.999, (1 + it) / (10 + it))
            for u, v in zip(ema.parameters(), net.parameters()):
                u.lerp_(v, 1 - r)
        log.append(torch.stack((pose, geo, vel, dur, gn)).detach())
        if it % 500 == 0:
            print(it, "pose %.3f geo %.3f vel %.3f dur %.3f gn %.2f" % tuple(torch.stack(log).mean(0).tolist()), f"{it / (time.time() - t0):.1f} it/s", flush=True)
            log = []
        if it % A.every == 0 or it == A.steps:
            for k, pl in plans.items():
                q = generate(ema, data, pl, total)
                S(f"{A.name}_{k}", q, dict(step=it))
                save(f"{A.corpus}_{A.name}_{k}", q)
    torch.save(dict(state=ema.state_dict(), vocab=data.vocab, signers=data.signers, args=vars(A)), ROOT / "ckpt" / f"{A.corpus}_{A.name}.pt")
    for w in (1.2, 1.4):
        S(f"{A.name}_pred_gain{w}", generate(ema, data, plans["pred"], total, gain=w))


if __name__ == "__main__":
    main()
