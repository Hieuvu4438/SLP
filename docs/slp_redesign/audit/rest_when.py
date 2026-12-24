"""Where in the clip is the left hand's DTW cost paid? Split by position in the clip and by the state of the reference. (CPU)

usage: rest_when.py <corpus> <system> [...]
Columns: share of the clip (reference time); rows: cost per clip at reference frames with / without a left hand, and how
often the reference and the system rest there (system: hand within 0.6 of the constant pose).
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split
from nohand import path

EDGE = np.array([0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0001])


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n, off = len(sp.inputs), d["off"]
    ok = d["ok"][:, 0].numpy()
    ref = [~ok[a:b] for a, b in zip(off[:-1], off[1:])]
    zero = fk.normalize(torch.zeros(1, 133))[0, 30:75].numpy()

    def hands(seqs):
        h = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())[1][:, 0].numpy()
        return np.split(h, np.cumsum([len(s) for s in seqs])[:-1])

    H = hands([np.asarray(sp.targets[i], np.float32) for i in range(n)])
    print("position " + " ".join(f"{a:5.2f}+" for a in EDGE[:-1]))
    first = True
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        near = [np.sqrt(((q[:, 30:75] - zero) ** 2).mean(1)) < 0.6 for q in x]
        h = hands(x)
        P = Parallel(n_jobs=8, batch_size=8)(delayed(path)(p, r) for p, r in zip(h, H))
        T = np.zeros((6, len(EDGE) - 1))
        for k, p in enumerate(P):
            i, j = p[:, 0], p[:, 1]
            e = np.linalg.norm(h[k][i] - H[k][j], axis=-1).mean(-1)
            b, m = np.digitize(j / len(H[k]), EDGE) - 1, ref[k][j]
            for s, u in enumerate((m, ~m)):
                np.add.at(T[s], b[u], e[u])
                np.add.at(T[2 + s], b[u], 1)
            np.add.at(T[4], b, near[k][i])
            np.add.at(T[5], b, 1)
        if first:
            print("reference without hand, share of steps".ljust(52), " ".join(f"{v:6.2f}" for v in T[2] / T[5]))
            first = False
        for s, w in enumerate(("cost per clip, reference without hand", "cost per clip, reference with hand")):
            print(f"{a[:22]:22s} {w:38s}", " ".join(f"{v:6.3f}" for v in T[s] / n), f"| {T[s].sum() / n:.3f}")
        print(f"{a[:22]:22s} {'share of steps at rest':38s}", " ".join(f"{v:6.2f}" for v in T[4] / T[5]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
