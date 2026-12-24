"""Why is the hand DTW of one system lower than that of another? (CPU)

Splits the metric into left / right hand, and tests smoothing and swapping of streams.
usage: hand_gap.py <corpus> <system> [...]     systems: V23 or names under outputs/slp_redesign/pred
"""

import sys

import numpy as np
import torch
from jitter import low
from joblib import Parallel, delayed
from kit import fk_model, joints, load, split


def pair(a, b):
    from slp.evaluation.metrics import dtw_cost

    torch.set_num_threads(1)
    (ba, ha), (bb, hb) = a, b
    out = []
    for x, y in ((ba, bb), (ha[:, 0], hb[:, 0]), (ha[:, 1], hb[:, 1])):
        c = torch.cdist(torch.as_tensor(x).double().transpose(0, 1), torch.as_tensor(y).double().transpose(0, 1)).mean(0).numpy()
        out.append(dtw_cost(c)[0])
    return out


def main(c, names):
    from common import load as old

    sp, fk = split(c), fk_model("cpu")
    ids = list(range(len(sp.inputs)))
    gt = [np.asarray(sp.targets[i], np.float32) for i in ids]

    @torch.no_grad()
    def fkall(seqs):
        b, h = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())
        e = np.cumsum([len(s) for s in seqs])[:-1]
        return list(zip(np.split(b.numpy(), e), np.split(h.numpy(), e)))

    G = fkall(gt)

    def show(tag, seqs):
        r = np.array(Parallel(n_jobs=12, batch_size=8)(delayed(pair)(a, b) for a, b in zip(fkall(seqs), G))).mean(0)
        print(f"{tag:28s} body {r[0]:.3f} left {r[1]:.3f} right {r[2]:.3f} hand {r[1:].mean():.3f}", flush=True)

    for n in names:
        z = old(f"{c}_free") if n == "V23" else dict(enumerate(load(f"{c}_{n}")))
        x = [np.asarray(z[i], np.float32) for i in ids]
        show(n, x)
        show(n + " low 3 Hz", [low(s, 3) for s in x])
        show(n + " low 1.5 Hz", [low(s, 1.5) for s in x])
        r = np.random.default_rng(0)
        for a in (0.1, 0.2):  # smooth random hand motion, 2 Hz, in normalised units
            y = []
            for s in x:
                e = low(r.standard_normal(s.shape).astype(np.float32), 2)
                e *= a / max(e.std(), 1e-6)
                e[:, :30] = e[:, 120:] = 0
                y.append(s + e)
            show(n + f" + finger wobble {a}", y)
        m = np.mean(np.concatenate(x), 0)
        for g in (0.8, 1.2):
            show(n + f" size x{g}", [m + g * (s - m) for s in x])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
