"""Left hand: resting share and cost per clip, by how often the reference has no left hand. (CPU)

usage: rest_bins.py <corpus> <system> [...]
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split
from nohand import path


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n, off = len(sp.inputs), d["off"]
    ok = d["ok"][:, 0].numpy()
    ref = [~ok[a:b] for a, b in zip(off[:-1], off[1:])]
    share = np.array([r.mean() for r in ref])
    bins = np.digitize(share, [0.001, 0.1, 0.3, 0.5])
    zero = fk.normalize(torch.zeros(1, 133))[0, 30:75].numpy()
    e = np.cumsum([len(r) for r in ref])[:-1]
    H = np.split(joints(fk, torch.as_tensor(np.concatenate([np.asarray(sp.targets[i], np.float32) for i in range(n)])).float())[1][:, 0].numpy(), e)
    print("clips per bin", np.bincount(bins).tolist(), "reference share", [round(share[bins == b].mean(), 2) for b in range(5)], "| runs per clip %.2f, median length %.0f" % (np.mean([len(runs(r)) for r in ref]), np.median(np.concatenate([runs(r) for r in ref]))))
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        near = [np.sqrt(((q[:, 30:75] - zero) ** 2).mean(1)) < 0.6 for q in x]
        h = np.split(joints(fk, torch.as_tensor(np.concatenate(x)).float())[1][:, 0].numpy(), np.cumsum([len(q) for q in x])[:-1])
        P = Parallel(n_jobs=8, batch_size=8)(delayed(path)(p, r) for p, r in zip(h, H))
        cost, rest, hand = np.zeros(n), np.zeros(n), np.zeros(n)
        for k, (p, u, v) in enumerate(zip(P, h, H)):
            s = np.linalg.norm(u[p[:, 0]] - v[p[:, 1]], axis=-1).mean(-1)
            m = ref[k][p[:, 1]]
            cost[k], rest[k], hand[k] = s.sum(), s[m].sum(), s[~m].sum()
        own = np.array([q.mean() for q in near])
        print(f"{a:30s} left {cost.mean():.2f} | rest share by bin", [round(own[bins == b].mean(), 2) for b in range(5)], "| cost at no-hand", [round(rest[bins == b].mean(), 2) for b in range(5)], "| at hand", [round(hand[bins == b].mean(), 2) for b in range(5)], "| runs %.2f, median %.0f" % (np.mean([len(runs(r)) for r in near]), np.median(np.concatenate([runs(r) for r in near]))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
