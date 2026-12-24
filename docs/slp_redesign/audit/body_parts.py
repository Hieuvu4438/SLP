"""Which joints carry the body DTW, and how often each arm rests? (CPU)

Splits the body DTW cost of every clip into its 12 joints along the metric's own path.
usage: body_parts.py <corpus> <system> [...]        system: V23, SES or a name under outputs/slp_redesign/pred
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import fk_model, joints, load, split

NAMES = ["neck", "shoulder L", "shoulder R", "elbow L", "elbow R", "wrist L", "wrist R", "face"]
GROUP = [[0], [1], [2], [3], [4], [5], [6], [7, 8, 9, 10, 11]]


def cost(a, b):
    from slp.evaluation.metrics import dtw_path

    d = np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))  # [Ta,Tb,12]
    i, j = dtw_path(d.mean(-1))
    return d[i, j].sum(0) / 12


@torch.no_grad()
def bodies(fk, seqs):
    b = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())[0].numpy()
    return np.split(b, np.cumsum([len(s) for s in seqs])[:-1])


def main(c, *names):
    from common import load as old

    torch.set_num_threads(4)
    sp, fk = split(c), fk_model("cpu")
    n = len(sp.inputs)
    G = bodies(fk, [np.asarray(sp.targets[i], np.float32) for i in range(n)])

    def rest(B, w):
        return 100 * np.mean([(b[:, w, 1] - b[:, 0, 1] < -0.35).mean() for b in B])

    print(f"{'':16s}" + "".join(f"{s:>11s}" for s in NAMES) + f"{'sum':>8s}{'rest L':>8s}{'rest R':>8s}")
    print(f"{'GT':16s}" + " " * 96 + f"{rest(G, 5):8.1f}{rest(G, 6):8.1f}")
    for a in names:
        z = old(f"{c}_" + {"V23": "free", "SES": "cldahot"}[a]) if a in ("V23", "SES") else dict(enumerate(load(f"{c}_{a}")))
        P = bodies(fk, [np.asarray(z[i], np.float32) for i in range(n)])
        r = np.array(Parallel(12, batch_size=8)(delayed(cost)(p, g) for p, g in zip(P, G))).mean(0)
        print(f"{a:16s}" + "".join(f"{r[g].sum():11.3f}" for g in GROUP) + f"{r.sum():8.3f}{rest(P, 5):8.1f}{rest(P, 6):8.1f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
