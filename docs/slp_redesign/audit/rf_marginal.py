"""The flow refiner started from the signer-averaged regression instead of the hidden-signer one. (CPU)

usage: rf_marginal.py <corpus> <refiner checkpoint>
"""

import sys

import numpy as np
import torch
from g2m import Data
from g2m2 import layout, val_plan
from g2m3 import Refiner, load_base
from kit import DEV, ROOT, Scorer, frames, save


@torch.no_grad()
def run(net, base, sigma, data, plans, totals, W, tau, steps, signer=None, seed=0, bs=64):
    U, V, out = len(data.vocab), len(data.signers), []
    gen = torch.Generator(DEV).manual_seed(seed)
    for q in range(0, len(plans), bs):
        P, N = plans[q : q + bs], totals[q : q + bs]
        K = max(len(p) for p, _ in P) + 2
        g, gm = torch.full((len(P), K), U, device=DEV), torch.zeros(len(P), K, dtype=torch.bool, device=DEV)
        for b, (p, _) in enumerate(P):
            g[b, : len(p) + 2] = torch.tensor([data.ix["<s>"]] + [data.ix.get(z, U) for z in p] + [data.ix["</s>"]])
            gm[b, : len(p) + 2] = True
        n, T, cf = torch.tensor(N, device=DEV), (max(N) + 3) // 4 * 4, torch.ones(len(P), K, device=DEV)

        def sid(k):
            return torch.full((len(P),), k, device=DEV)

        enc = {k: base.encode(g, gm, sid(k), cf) for k in range(V)}
        L = layout(sum(W[k] * enc[k][1] for k in enc), gm, n, T)
        mu = sum(W[k] * base(enc[k][0], *L, sid(k)).float() for k in enc)
        s1 = sid(V if signer is None else signer)
        h, _ = net.encode(g, gm, s1, cf)
        x = mu + tau * sigma * torch.randn(mu.shape, device=DEV, generator=gen)
        ts = torch.linspace(0, 1, steps + 1, device=DEV)
        for i in range(steps):
            x1 = net(h, *L, s1, x, mu, ts[i].expand(len(P))).float()
            x = x + (ts[i + 1] - ts[i]) * (x1 - x) / (1 - ts[i]) if i < steps - 1 else x1
        out += [x[b, :k].cpu().numpy() for b, k in enumerate(N)]
    return out


def main(c, name):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    base, _ = load_base(c, st["base"])
    net = Refiner(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], 0.0).to(DEV).eval()
    net.load_state_dict(st["state"])
    data, S, total, plan = Data(c, st["vocab"], st["signers"]), Scorer(c), frames(c), val_plan(c, "mbart")
    share = np.array([data.d["signer"].count(k) for k in data.signers], float)
    W = (share / share.sum()).tolist()
    for tau, steps in ((1.0, 6), (1.0, 3)):
        x = run(net, base, st["sigma"].to(DEV), data, plan, total, W, tau, steps)
        S(f"rfm_{name}_tau{tau}_n{steps}", x)
        save(f"{c}_rfm_{name}_tau{tau}_n{steps}", x)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
