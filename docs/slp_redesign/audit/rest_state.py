"""Who knows when the left hand is out of sight? Clip level and frame level, for stored outputs. (CPU)

usage: rest_state.py <corpus> <system> [...]
"""

import sys

import numpy as np
import torch
from kit import fk_model, load, pack, split
from sklearn.metrics import roc_auc_score


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n = len(sp.inputs)
    ok = d["ok"][:, 0].numpy()
    off = d["off"]
    zero = fk.normalize(torch.zeros(1, 133))[0, 30:75].numpy()
    ref = [~ok[a:b] for a, b in zip(off[:-1], off[1:])]
    share = np.array([r.mean() for r in ref])
    print("reference: share of frames without a left hand %.3f, clips above 30%%: %.2f" % (np.concatenate(ref).mean(), (share > 0.3).mean()))
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        s = [-np.sqrt(((q[:, 30:75] - zero) ** 2).mean(1)) for q in x]  # high = close to the constant pose
        w = [np.interp(np.linspace(0, 1, len(r)), np.linspace(0, 1, len(q)), q) for q, r in zip(s, ref)]
        cs = np.array([q.mean() for q in w])
        inside = [roc_auc_score(r, q) for q, r in zip(w, ref) if 0.05 < r.mean() < 0.95]
        dist = [np.sqrt(((q[:, 30:75] - zero) ** 2).mean(1)) for q in x]
        t = np.concatenate(dist)
        print(f"{a:28s} frames at the constant pose (<.3) {(t < 0.3).mean():.3f}, near it (<.6) {(t < 0.6).mean():.3f}, mean distance {t.mean():.2f} | clip-level correlation with the missing share {np.corrcoef(cs, share)[0, 1]:.2f} | frame AUC over all {roc_auc_score(np.concatenate(ref), np.concatenate(w)):.3f}, inside a clip {np.mean(inside):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
