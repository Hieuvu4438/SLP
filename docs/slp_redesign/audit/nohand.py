"""What do the arms do in the reference frames that have no left hand, and what do the systems do there? (CPU)

usage: nohand.py <corpus> <system> [...]
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import fk_model, joints, load, pack, split
from left_steps import steps  # noqa: F401  (same path convention)


def path(a, b):
    from slp.evaluation.metrics import dtw_path

    torch.set_num_threads(1)
    c = torch.cdist(torch.as_tensor(a).double().transpose(0, 1), torch.as_tensor(b).double().transpose(0, 1)).mean(0).numpy()
    p = np.asarray(dtw_path(c))
    return p if p.shape[-1] == 2 else p.T


def main(c, names):
    from common import load as old

    sp, fk, d = split(c), fk_model("cpu"), pack(c, "val")
    n = len(sp.inputs)
    gt = [np.asarray(sp.targets[i], np.float32) for i in range(n)]
    ok = d["ok"][:, 0].numpy()

    @torch.no_grad()
    def geo(seqs):
        x = torch.as_tensor(np.concatenate(seqs)).float()
        b, h = joints(fk, x)
        r = fk.soke_to_rotmats_and_expr(x)[0]  # [N,55?,3,3] local rotations
        e = np.cumsum([len(s) for s in seqs])[:-1]
        wr = (b[:, 5] - b[:, 0]).numpy()
        ang = torch.rad2deg(torch.arccos(((r[:, 8].diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))).numpy()
        dirs = torch.nn.functional.normalize(h[:, 0, 9], dim=-1).numpy()  # wrist -> middle finger base: palm direction
        return x.numpy(), wr, ang, dirs, np.split(h[:, 0].numpy(), e), e

    X, wr, ang, dr, H, e = geo(gt)
    for tag, m in (("with hand", ok), ("no hand", ~ok)):
        print(f"reference {tag:10s} frames {m.mean():.3f} | wrist height above neck {np.quantile(wr[m, 1], [0.1, 0.5, 0.9]).round(2)} m | local wrist rotation {np.quantile(ang[m], [0.1, 0.5, 0.9]).round(0)} deg | palm direction mean {dr[m].mean(0).round(2)} length {np.linalg.norm(dr[m].mean(0)):.2f}")
    for a in names:
        z = old(f"{c}_free") if a == "V23" else dict(enumerate(load(f"{c}_{a}")))
        s = [np.asarray(z[i], np.float32) for i in range(n)]
        _, w, g, q, h, f = geo(s)
        P = Parallel(n_jobs=8, batch_size=8)(delayed(path)(p, r) for p, r in zip(h, H))
        off_s, off_g = np.r_[0, f], np.r_[0, e]
        i, j = np.concatenate([p[:, 0] + o for p, o in zip(P, off_s)]), np.concatenate([p[:, 1] + o for p, o in zip(P, off_g)])
        m = ~ok[j]
        cosang = (q[i[m]] * dr[j[m]]).sum(1).clip(-1, 1)
        print(f"{a:24s} at no-hand steps: wrist height {np.median(w[i[m], 1]):.2f} (reference {np.median(wr[j[m], 1]):.2f}) | palm direction error {np.degrees(np.arccos(cosang)).mean():.0f} deg | direction mean {q[i[m]].mean(0).round(2)} | local wrist rotation {np.median(g[i[m]]):.0f} deg", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
