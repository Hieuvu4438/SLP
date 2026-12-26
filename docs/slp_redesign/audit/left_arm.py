"""The left arm: is it up when it should rest, and does it rest in the right place? (CPU, validation)

A wrist is "up" when it is less than 25 cm above the pelvis-to-neck half height, i.e. height of the wrist over that of the pelvis
is more than 40 % of the height of the neck. Frames are paired along the warping path of the body.
usage: left_arm.py <corpus> <system> ...
"""

import sys

import numpy as np
import torch
from kit import fk_model, joints, split
from parts import outputs

from slp.evaluation.metrics import dtw_path


@torch.no_grad()
def main(c, *names):
    torch.set_num_threads(6)
    va, fk = split(c), fk_model("cpu")
    body = lambda x: joints(fk, torch.from_numpy(np.asarray(x, np.float32)))[0].numpy()
    G = [body(x) for x in va.targets]
    up = lambda b, k: b[:, k, 1] > 0.4 * b[:, 0, 1]
    print("reference: left up %.1f %%, right up %.1f %% of frames" % tuple(100 * np.concatenate([up(b, k) for b in G]).mean() for k in (5, 6)))
    h = np.concatenate([b[~up(b, 5), 5, 1] for b in G]) * 100
    print("height of the resting left wrist over the pelvis, cm, 5/25/50/75/95 %:", np.percentile(h, [5, 25, 50, 75, 95]).round(0))
    for a in names:
        y = outputs(c, a, va)
        U, V, E, H = [], [], [], []
        for i in sorted(y):
            b = body(y[i])
            p, q = dtw_path(np.linalg.norm(b[:, None] - G[i][None], axis=-1).mean(-1))
            U.append(up(b, 5)[p]); V.append(up(G[i], 5)[q])
            E.append(100 * np.linalg.norm(b[p][:, [3, 5]] - G[i][q][:, [3, 5]], axis=-1).sum(-1) / 12)
            H.append(100 * (b[p][:, 5, 1] - G[i][q][:, 5, 1]))
        U, V, E, H = map(np.concatenate, (U, V, E, H))
        print(f"\n{a}: left arm adds {E.mean():.3f} cm to the mean over the 12 joints")
        for n, m in (("both rest", ~U & ~V), ("both up", U & V), ("up, should rest", U & ~V), ("rests, should be up", ~U & V)):
            print(f"   {n:20s} {100 * m.mean():5.1f} % of frames | cost {E[m].mean():.3f} | share {E[m].sum() / len(E):.3f} | height error {H[m].mean():+.1f} cm")


if __name__ == "__main__":
    main(*sys.argv[1:])
