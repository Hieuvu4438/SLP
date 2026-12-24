"""Pilot: residual flow refiner on a frozen g2m4 / t2m regressor.

Training: the regressor renders the training clip in the style of its own signer; the reference is warped smoothly onto
that time line; the flow learns the clean motion from  regression + sigma * noise.  What the regressor already explains
(content, signer posture) therefore stays outside the residual.
Test: the base is the signer-averaged regression (text only) or one signer's; the refiner adds the residual.
usage: refine.py <corpus> <name> --base <checkpoint> [--text] ...
"""

import argparse
import math
import time

import numpy as np
import torch
from g2m3 import sample_at, warp
from g2m4 import Net, export, fill, layout, load_plan, marginal, settle
from kit import DEV, ROOT, Scorer, fk_model, frames, joints, pack, save
from t2m import TextNet, stored_data, stored_encoder, stored_plan
from torch import nn
from torch.nn import functional as F


def refiner(cls):
    class Refiner(cls):
        def __init__(self, n_gloss, n_signer, d, layers, drop):
            self.extra = 2
            super().__init__(n_gloss, n_signer, d, layers, True, drop, 133)
            self.inp = nn.Conv1d(2 * 135, d, 5, padding=2)

        def forward(self, h, a, e, idx, fm, s, xt, mu, t):
            pad = torch.zeros_like(xt[..., :2])
            return mu[..., :133] + super().forward(h, a, e, idx, fm, s, torch.cat((xt, pad, mu), -1), t)[..., :133]

    return Refiner


def load_base(c, name, text):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    a = st["args"]
    Net.extra, TextNet.state, TextNet.link = 26 if a.get("arms") else 2, a.get("state", False), a.get("link", False)
    net = (TextNet if text else Net)(len(st["vocab"]), len(st["signers"]), a["d"], a["layers"], False, 0.0).to(DEV)
    net.load_state_dict(st["state"])
    net.mode, net.noplan = a.get("mode", "soft"), a.get("noplan", False)
    return net.eval().requires_grad_(False), st


@torch.no_grad()
def generate(net, base, sigma, data, plans, totals, enc=None, texts=None, signer="share", tau=1.0, steps=6, seed=0, bs=64, cut=0.2, style=None):
    """signer: base style (g2m4.marginal); style: signer index given to the refiner, None = hidden"""
    net.eval()
    V, out, order = len(data.signers), [None] * len(plans), np.argsort(totals)
    gen = torch.Generator(DEV).manual_seed(seed)
    for q in range(0, len(plans), bs):
        ids = order[q : q + bs]
        P, N = [plans[i] for i in ids], [totals[i] for i in ids]
        g, w, gm = fill(P, data)
        n, T = torch.tensor(N, device=DEV), (max(N) + 3) // 4 * 4
        s1 = torch.full((len(P),), V if style is None else style, device=DEV)
        with torch.autocast("cuda", torch.bfloat16):
            if enc:
                tx = enc([texts[i] for i in ids], P)
                base.text(*tx, n)
                net.text(*tx, n)
            ld = torch.log(torch.stack((torch.ones_like(n), n - 2, torch.ones_like(n)), 1).float()) if base.noplan else None
            mu, ld = marginal(base, data, g, gm, w, n, T, signer, ld, True)
            L = layout(ld, gm, n, T)
            if mu.shape[-1] == 159:
                mu = settle(mu, L[3], cut)
            h, _ = net.encode(g, gm, s1, w)
            x = mu[..., :133] + tau * sigma * torch.randn((*mu.shape[:2], 133), device=DEV, generator=gen)
            ts = torch.linspace(0, 1, steps + 1, device=DEV)
            for i in range(steps):
                x1 = net(h, *L, s1, x, mu, ts[i].expand(len(P))).float()
                x = x + (ts[i + 1] - ts[i]) * (x1 - x) / (1 - ts[i]) if i < steps - 1 else x1
        for i, y in zip(ids, export(torch.cat((x, mu[..., 133:]), -1), N, cut)):
            out[i] = y
    net.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--base", required=True)
    p.add_argument("--text", action="store_true", help="the base is a t2m model")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--every", type=int, default=2000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--geo", type=float, default=1.0)
    p.add_argument("--vel", type=float, default=1.0)
    p.add_argument("--pmix", type=float, default=0.5)
    p.add_argument("--sdrop", type=float, default=0.3)
    p.add_argument("--plan", default="plan")
    p.add_argument("--drop", type=float, default=0.1)
    A = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng, fk = np.random.default_rng(0), fk_model()
    base, st = load_base(A.corpus, A.base, A.text)
    data, words = stored_data(A.corpus, fk, st), st["args"].get("words")
    U, V = len(data.vocab), len(data.signers)
    net, ema = (refiner(TextNet if A.text else Net)(U, V, st["args"]["d"], A.layers, A.drop).to(DEV) for _ in range(2))
    own = net.state_dict()
    net.load_state_dict({k: v for k, v in st["state"].items() if k in own and v.shape == own[k].shape and not k.startswith("post.3")}, strict=False)
    ema.load_state_dict(net.state_dict())
    net.mode = ema.mode = base.mode
    enc = stored_encoder(A.corpus, st, data) if A.text else None
    opt = torch.optim.AdamW(net.parameters(), A.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    S, total, vt = Scorer(A.corpus, fk), frames(A.corpus), pack(A.corpus, "val")["texts"]
    plans = dict(text=stored_plan(A.corpus, st, data, vt)) if base.noplan or words else dict(gt=[(g, None) for g in S.gloss], pred=load_plan(A.corpus, A.plan))
    seen = st["args"].get("plan", "plan") if words else A.plan  # word plans in learned order come from a planner, too
    cv = None if base.noplan or (words and seen == "plan") or not A.pmix else load_plan(A.corpus, seen + "_train")
    keep, pool, log, t0 = np.array(data.keep), [], [], time.time()

    def prepare(ids):
        """base output on the reference time line, warped reference, plan inputs"""
        B = data.batch(ids, rng)
        use = [bool(cv and rng.random() < A.pmix and cv[i][0]) for i in ids]
        P = [cv[i] if u else ([q[0] for q in data.d["windows"][i][1:-1]], None) for i, u in zip(ids, use)]
        g, w, gm = fill(P, data, B["g"].shape[1])
        e = g.shape[1] - B["g"].shape[1]
        a, z, me = F.pad(B["a"], (0, e)), F.pad(B["e"], (0, e)), torch.tensor(use, device=DEV)
        n = B["fm"].sum(1)
        tx = enc([data.d["texts"][i] for i in ids], P) if enc else None
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            if enc:
                base.text(*tx, n)
            h, ld = base.encode(g, gm, B["s"], w)
            a1, z1, i1, _ = layout(ld, gm, n, B["idx"].shape[1])
            L = [torch.where(me[:, None], u, v) for u, v in ((a1, a), (z1, z), (i1, B["idx"]))]
            mu = base(h, *L, B["fm"], B["s"]).float()
            mu = settle(mu, B["fm"]) if mu.shape[-1] == 159 else mu
        with torch.no_grad():
            f = warp(B, *joints(fk, mu[..., :133]))
            y = {k: sample_at(B[k], f) for k in ("x", "body", "hands")}
            y["ok"] = sample_at(B["ok"].float(), f) > 0.99
        return B, mu, y, L, (g, gm, w), tx

    v = k = 0.0
    for _ in range(40):
        B, mu, y, *_ = prepare(rng.choice(keep, A.bs))
        m = B["fm"][..., None] * F.pad(y["ok"].float().repeat_interleave(45, 2), (30, 13), value=1.0)
        v, k = v + ((y["x"] - mu[..., :133]) ** 2 * m).sum((0, 1)), k + m.sum((0, 1))
    sigma = (v / k).sqrt().clamp(0.05, 1.5)
    print("residual spread body %.2f hands %.2f face %.2f" % (sigma[:30].mean(), sigma[30:120].mean(), sigma[120:].mean()), flush=True)

    def d(z):
        return z[:, 1:] - z[:, :-1]

    for it in range(1, A.steps + 1):
        for q in opt.param_groups:
            q["lr"] = A.lr * min(1, it / 500) * (0.5 * (1 + math.cos(math.pi * it / A.steps)) + 1e-3)
        if not pool:
            o = rng.permutation(keep)
            o = o[np.argsort(data.len[o] + rng.uniform(-12, 12, len(o)))]
            pool = [o[s : s + A.bs] for s in range(0, len(o) - A.bs + 1, A.bs)]
            pool = [pool[k] for k in rng.permutation(len(pool))]
        B, mu, y, L, (g, gm, w), tx = prepare(pool.pop())
        t = torch.rand(len(mu), device=DEV) if it % 2 else torch.sigmoid(torch.randn(len(mu), device=DEV))
        x0 = mu[..., :133] + sigma * torch.randn_like(mu[..., :133])
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * y["x"]
        s = torch.where(torch.rand(len(g), device=DEV) < A.sdrop, V, B["s"])
        with torch.autocast("cuda", torch.bfloat16):
            if enc:
                net.text(*tx, B["fm"].sum(1))
            h, _ = net.encode(g, gm, s, w)
            x1 = net(h, *L, B["fm"], s, xt, mu, t)
        x1 = x1.float()
        m, ok = B["fm"].float(), y["ok"].float()
        w0 = m / m.sum()
        dx = F.smooth_l1_loss(x1 / sigma, y["x"] / sigma, beta=0.5, reduction="none")
        pose = ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1) + (dx[..., 30:120].view(*m.shape, 2, 45).mean(-1) * ok).mean(-1)) * w0).sum()
        body, hands = joints(fk, x1)
        geo = 10 * (((body - y["body"]).norm(dim=-1).mean(-1) + ((hands - y["hands"]).norm(dim=-1).mean(-1) * ok).mean(-1)) * w0).sum()
        vel = 10 * (((d(body) - d(y["body"])).norm(dim=-1).mean(-1) + ((d(hands) - d(y["hands"])).norm(dim=-1).mean(-1) * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w0[:, 1:] * m[:, :-1]).sum()
        loss = pose + A.geo * geo + A.vel * vel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            r = min(0.999, (1 + it) / (10 + it))
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, 1 - r)
        log.append(torch.stack((pose, geo, vel, gn)).detach())
        if it % 500 == 0:
            print(it, "pose %.3f geo %.3f vel %.3f gn %.2f" % tuple(torch.stack(log).mean(0).tolist()), f"{it / (time.time() - t0):.1f} it/s", flush=True)
            log = []
        if it % A.every == 0 or it == A.steps:
            for k, pl in plans.items():
                x = generate(ema, base, sigma, data, pl, total, enc, vt)
                S(f"{A.name}_{k}", x, dict(step=it))
                save(f"{A.corpus}_{A.name}_{k}", x)
    torch.save(dict(state=ema.state_dict(), sigma=sigma, base=A.base, vocab=data.vocab, signers=data.signers, args=vars(A) | dict(d=st["args"]["d"], state=getattr(base, "state", False), link=getattr(base, "link", False))), ROOT / "ckpt" / f"{A.corpus}_{A.name}.pt")
    k = list(plans)[-1]
    for tag, o in (("tau0.5", dict(tau=0.5)), ("n3", dict(steps=3)), ("seed1", dict(seed=1))):
        x = generate(ema, base, sigma, data, plans[k], total, enc, vt, **o)
        S(f"{A.name}_{k}_{tag}", x)
        save(f"{A.corpus}_{A.name}_{k}_{tag}", x)


if __name__ == "__main__":
    main()
