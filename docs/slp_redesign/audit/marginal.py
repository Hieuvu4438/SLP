"""Signer unknown at test time: hidden-signer token, or the average over all training signers' renderings? (CPU)

Every signer renders the same plan on the same time line; the poses are averaged with the training share of each
signer or uniformly. usage: marginal.py <corpus> <g2m2 checkpoint>
"""

import sys

import numpy as np
import torch
from g2m import Data
from g2m2 import Net, layout, val_plan
from kit import DEV, ROOT, Scorer, frames, save


@torch.no_grad()
def render(net, data, plans, totals, W, ld_weights=None, bs=64):
    """W: signer weights of the pose (and of the log-durations unless ld_weights is given); last entry = hidden signer"""
    U, out = len(data.vocab), []
    for q in range(0, len(plans), bs):
        P, N = plans[q : q + bs], totals[q : q + bs]
        K = max(len(p) for p, _ in P) + 2
        g, gm = torch.full((len(P), K), U, device=DEV), torch.zeros(len(P), K, dtype=torch.bool, device=DEV)
        for b, (p, _) in enumerate(P):
            g[b, : len(p) + 2] = torch.tensor([data.ix["<s>"]] + [data.ix.get(z, U) for z in p] + [data.ix["</s>"]])
            gm[b, : len(p) + 2] = True
        n, T, cf = torch.tensor(N, device=DEV), (max(N) + 3) // 4 * 4, torch.ones(len(P), K, device=DEV)
        S, Q = [k for k in range(len(W)) if W[k] > 0], ld_weights or W
        enc = {k: net.encode(g, gm, torch.full((len(P),), k, device=DEV), cf) for k in range(len(W)) if W[k] > 0 or Q[k] > 0}
        ld = sum(Q[k] * enc[k][1] for k in enc)
        x = sum(W[k] * net(enc[k][0], *layout(ld, gm, n, T), torch.full((len(P),), k, device=DEV)).float() for k in S)
        out += [x[b, :k].cpu().numpy() for b, k in enumerate(N)]
    return out


def main(c, name):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    net = Net(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], False, 0.0).to(DEV).eval()
    net.load_state_dict(st["state"], strict=False)
    data, S, total, plan = Data(c, st["vocab"], st["signers"]), Scorer(c), frames(c), val_plan(c, "mbart")
    V = len(data.signers)
    share = np.array([data.d["signer"].count(k) for k in data.signers], float)
    share /= share.sum()
    for tag, w in (("hidden", np.r_[np.zeros(V), 1]), ("share", np.r_[share, 0]), ("uniform", np.r_[np.ones(V) / V, 0]), ("sqrt", np.r_[np.sqrt(share) / np.sqrt(share).sum(), 0]), ("top3", np.r_[np.where(share >= np.sort(share)[-3], 1 / 3, 0), 0])):
        x = render(net, data, plan, total, w.astype(np.float32).tolist())
        S(f"marginal_{name}_{tag}", x)
        save(f"{c}_marginal_{name}_{tag}", x)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
