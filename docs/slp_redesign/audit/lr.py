"""Left and right hand DTW by how many reference frames have no left hand; how often a system outputs the constant pose. (CPU)

usage: lr.py <corpus> <system> [...]     V23 or names under outputs/slp_redesign/pred
"""

import sys

import numpy as np
import torch
from hand_gap import pair
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split

BINS = [(-0.01, 0.0), (0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0)]


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n = len(sp.inputs)
    gt = [np.asarray(sp.targets[i], np.float32) for i in range(n)]
    miss = np.array([1 - d["ok"][d["off"][i] : d["off"][i + 1]].float().mean(0).numpy() for i in range(n)])
    z0 = fk.normalize(torch.zeros(1, 133))[0].numpy()

    @torch.no_grad()
    def fkall(seqs):
        b, h = joints(fk, torch.as_tensor(np.concatenate(seqs)).float())
        e = np.cumsum([len(s) for s in seqs])[:-1]
        return list(zip(np.split(b.numpy(), e), np.split(h.numpy(), e)))

    G = fkall(gt)
    print("clips per bin of missing left-hand share", [int(((miss[:, 0] > a) & (miss[:, 0] <= b)).sum()) for a, b in BINS], "reference missing L/R %.3f %.3f" % tuple(1 - d["ok"].float().mean(0).numpy()))
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        r = np.array(Parallel(n_jobs=8, batch_size=8)(delayed(pair)(p, q) for p, q in zip(fkall(x), G)))
        y = np.concatenate(x)
        flat = [(np.abs(y[:, 30 + 45 * s : 75 + 45 * s] - z0[30 + 45 * s : 75 + 45 * s]).max(1) < 0.05).mean() for s in (0, 1)]
        near = [np.abs(y[:, 30 + 45 * s : 75 + 45 * s] - z0[30 + 45 * s : 75 + 45 * s]).mean() for s in (0, 1)]
        print("%-22s body %.3f left %.3f right %.3f hand %.3f | left by bin %s | constant pose L/R %.3f %.3f (mean distance %.2f %.2f)" % (a, *r.mean(0), r[:, 1:].mean(), " ".join("%.2f" % r[(miss[:, 0] > p) & (miss[:, 0] <= q), 1].mean() for p, q in BINS), *flat, *near), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
