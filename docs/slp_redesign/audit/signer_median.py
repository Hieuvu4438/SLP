"""How should the renderings of the training signers be merged when the signer is unknown? (CPU)

mean     weighted average of the poses
median   weighted geometric median per part (trunk + face, left arm + hand, right arm + hand) and per half second:
         the target metric adds plain distances, whose best constant is a median, and a median keeps to one of
         several alternatives (arm at rest or signing) instead of the place between them
nearest  the signer closest to the median, per clip
usage: signer_median.py <corpus> <checkpoint> [--gain 0|1]
"""

import argparse

import numpy as np
import torch
from g2m import Data
from g2m4 import ARM, export, load_plan
from gate_scan import render_batch
from kit import DEV, ROOT, Scorer, frames, save
from refine import load_base
from torch.nn import functional as F


def parts(size):
    trunk = [k for k in range(30) if k not in ARM[0] + ARM[1]] + list(range(120, 133))
    left, right = ARM[0] + list(range(30, 75)) + [133], ARM[1] + list(range(75, 120)) + [134]
    if size == 159:
        left, right = left + list(range(135, 147)), right + list(range(147, 159))
    return trunk, left, right


def median(X, w, width=13, rounds=12, scale=None):
    """X [S,T,D] renderings on one time line, w [S] -> [T,D]"""
    out = torch.zeros_like(X[0])
    for g in parts(X.shape[2]):
        y = X[:, :, g]
        z = y.clone()
        if z.shape[2] > 13 + 6:
            z[..., 12 + 45] = 3 * torch.sigmoid(z[..., 12 + 45])  # the state counts as much as a clear change of pose
        x = (w[:, None, None] * z).sum(0)
        for _ in range(rounds):
            d = (z - x).square().mean(-1)
            d = F.avg_pool1d(d[:, None], width, 1, width // 2, count_include_pad=False)[:, 0].sqrt()
            a = w[:, None] / (d + 0.02)
            a = a / a.sum(0)
            x = (a[..., None] * z).sum(0)
        out[:, g] = (a[..., None] * y).sum(0)
    return out


def restore(x, X, w, gain):
    if not gain:
        return x
    m, v = x.mean(0), x.var(0, unbiased=False)
    one = (w[:, None] * X.var(1, unbiased=False)).sum(0)
    z = m + (x - m) * (one.sqrt() / v.sqrt().clamp_min(1e-3)).clamp(1, 2) ** gain
    return torch.cat((z[:, :133], x[:, 133:135], z[:, 135:]), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--gain", type=float, nargs="+", default=[0.0, 1.0])
    p.add_argument("--width", type=int, nargs="+", default=[13])
    A = p.parse_args()
    f, S = ROOT / "cache" / f"{A.corpus}_{A.name}_persigner.pt", Scorer(A.corpus)
    net, st = load_base(A.corpus, A.name, False)
    data = Data(A.corpus, st["vocab"], st["signers"])
    if not f.exists():
        plan, total = load_plan(A.corpus, "plan"), frames(A.corpus)
        out, order = [None] * len(plan), np.argsort(total)
        with torch.no_grad():
            for q in range(0, len(plan), 32):
                ids = order[q : q + 32]
                P, N = [plan[i] for i in ids], [total[i] for i in ids]
                _, L, (g, gm, w, n) = render_batch([net], data, P, N, None, True, 0.0, raw=True)
                X = []
                for k in range(len(data.signers)):
                    s = torch.full((len(P),), k, device=DEV)
                    X.append(net(net.encode(g, gm, s, w)[0], *L, s).float())
                for b, i in enumerate(ids):
                    out[i] = torch.stack([x[b, : N[b]] for x in X]).half().cpu()
        torch.save(out, f)
    X = [x.float() for x in torch.load(f)]
    r = np.array([data.d["signer"].count(k) for k in data.signers], float)
    w = torch.tensor(r / r.sum()).float()
    todo = {"mean": lambda x: (w[:, None, None] * x).sum(0), **{f"median{k}": (lambda x, k=k: median(x, w, k)) for k in A.width}}

    def nearest(x):
        m = median(x, w)
        return x[int((x - m)[..., :133].square().mean((1, 2)).argmin())]

    todo["nearest"] = nearest
    for tag, h in todo.items():
        M = [h(x) for x in X]
        for gain in A.gain if tag != "nearest" else [0.0]:
            y = [export(restore(m, x, w, gain)[None].to(DEV), [len(m)])[0] for m, x in zip(M, X)]
            S(f"{A.name}_{tag}_g{gain:g}", y)
            save(f"{A.corpus}_{A.name}_{tag}_g{gain:g}", y)


if __name__ == "__main__":
    main()
