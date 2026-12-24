"""Where along the left-hand DTW path does the cost arise: reference frames with a hand or without one? (CPU)

usage: left_steps.py <corpus> <system> [...]
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split


def steps(a, b, ok):
    from slp.evaluation.metrics import dtw_path

    torch.set_num_threads(1)
    c = torch.cdist(torch.as_tensor(a).double().transpose(0, 1), torch.as_tensor(b).double().transpose(0, 1)).mean(0).numpy()
    p = np.asarray(dtw_path(c))
    p = p if p.shape[-1] == 2 else p.T
    v, m = c[p[:, 0], p[:, 1]], ~ok[p[:, 1]]
    return v[m].sum(), v[~m].sum(), m.sum(), (~m).sum()


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n = len(sp.inputs)
    gt = [np.asarray(sp.targets[i], np.float32) for i in range(n)]
    ok = [d["ok"][d["off"][i] : d["off"][i + 1], 0].numpy() for i in range(n)]

    @torch.no_grad()
    def left(seqs):
        _, h = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())
        return np.split(h[:, 0].numpy(), np.cumsum([len(s) for s in seqs])[:-1])

    G = left(gt)
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        r = np.array(Parallel(n_jobs=8, batch_size=8)(delayed(steps)(p, q, k) for p, q, k in zip(left([np.asarray(z[i], np.float32) for i in range(n)]), G, ok)))
        s = r.mean(0)
        print("%-20s left %.3f = no-hand frames %.3f (%.1f steps, %.4f each) + hand frames %.3f (%.1f steps, %.4f each)" % (a, s[0] + s[1], s[0], s[2], s[0] / s[2], s[1], s[3], s[1] / s[3]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
