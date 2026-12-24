"""Cost at reference frames without a left hand, split by what the system does there: resting or signing. (CPU)

usage: rest_split.py <corpus> <system> [...]
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split
from nohand import path


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n, off = len(sp.inputs), d["off"]
    ok = d["ok"][:, 0].numpy()
    ref = [~ok[a:b] for a, b in zip(off[:-1], off[1:])]
    zero = fk.normalize(torch.zeros(1, 133))[0, 30:75].numpy()

    def geo(seqs):
        b, h = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())
        e = np.cumsum([len(s) for s in seqs])[:-1]
        return np.split(h[:, 0].numpy(), e), np.split((b[:, 5] - b[:, 0]).numpy(), e)

    H, W = geo([np.asarray(sp.targets[i], np.float32) for i in range(n)])
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        near = [np.sqrt(((q[:, 30:75] - zero) ** 2).mean(1)) < 0.6 for q in x]
        h, w = geo(x)
        P = Parallel(n_jobs=8, batch_size=8)(delayed(path)(p, r) for p, r in zip(h, H))
        rows = []
        for k, p in enumerate(P):
            i, j = p[:, 0], p[:, 1]
            m = ref[k][j]
            u, v = h[k][i[m]], H[k][j[m]]
            du, dv = u[:, 9] / np.linalg.norm(u[:, 9], axis=-1, keepdims=True), v[:, 9] / np.linalg.norm(v[:, 9], axis=-1, keepdims=True)
            ang = np.degrees(np.arccos((du * dv).sum(-1).clip(-1, 1)))
            rows.append(np.stack((near[k][i[m]], np.linalg.norm(u - v, axis=-1).mean(-1), ang, w[k][i[m], 1], W[k][j[m], 1], np.linalg.norm(w[k][i[m]] - W[k][j[m]], axis=-1)), 1))
        r = np.concatenate(rows)
        t = r[:, 0] > 0
        print(f"{a:30s} steps per clip {len(r) / n:.1f}, resting there {t.mean():.2f} | resting: cost {r[t, 1].mean():.4f} direction {r[t, 2].mean():.0f} deg, wrist height {r[t, 3].mean():.2f} (ref {r[t, 4].mean():.2f}), wrist off {100 * r[t, 5].mean():.0f} cm | signing: cost {r[~t, 1].mean():.4f} direction {r[~t, 2].mean():.0f} deg, wrist height {r[~t, 3].mean():.2f} (ref {r[~t, 4].mean():.2f}), wrist off {100 * r[~t, 5].mean():.0f} cm", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
