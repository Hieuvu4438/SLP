"""Effect of the reference convention for unfitted hands (constant pose) on the hand score. (CPU)

A hand below the given height (wrist relative to the neck joint, metres) is replaced by the pose the references hold
when no hand was fitted. usage: absent.py <corpus> <system> [...]
"""

import sys

import numpy as np
import torch
from hand_gap import pair
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split
from scipy.ndimage import median_filter


def zero_pose(c):
    d = pack(c, "val")
    x, ok = d["X"].numpy(), d["ok"].numpy()
    return [x[~ok[:, s]][:, 30 + 45 * s : 75 + 45 * s].mean(0) for s in (0, 1)]


def main(c, names):
    from common import load as old

    sp, fk, z0 = split(c), fk_model("cpu"), zero_pose(c)
    n = len(sp.inputs)
    gt = [np.asarray(sp.targets[i], np.float32) for i in range(n)]

    @torch.no_grad()
    def fkall(seqs):
        b, h = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())
        e = np.cumsum([len(s) for s in seqs])[:-1]
        return list(zip(np.split(b.numpy(), e), np.split(h.numpy(), e)))

    G = fkall(gt)
    for name in names:
        z = old(f"{c}_free") if name == "V23" else dict(enumerate(load(f"{c}_{name}")))
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        F = fkall(x)
        for th in (None, -0.45, -0.40, -0.35, -0.30):
            y = []
            for s, (b, _) in zip(x, F):
                s = s.copy()
                if th is not None:
                    for k in (0, 1):
                        low = median_filter((b[:, 5 + k, 1] - b[:, 0, 1] < th).astype(np.uint8), 7, mode="nearest") > 0
                        s[low, 30 + 45 * k : 75 + 45 * k] = z0[k]
                y.append(s)
            r = np.array(Parallel(n_jobs=12, batch_size=8)(delayed(pair)(a, b) for a, b in zip(fkall(y), G))).mean(0)
            print(f"{name:14s} height {th}  body {r[0]:.3f} left {r[1]:.3f} right {r[2]:.3f} hand {r[1:].mean():.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
