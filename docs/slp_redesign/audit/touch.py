"""Do the two hands touch where they touch in the reference? (CPU, validation, stored outputs)

Touch = least distance between a joint of the left hand and a joint of the right hand (21 each) below 5 cm.
clips    clips with a touch of at least 3 frames; found = share of the reference's clips with one, right = share of the system's
frames   along the warping path of the body: how many of the reference's touching frames touch, and the other way round
wrists   the same clips by the distance of the wrists < 15 cm (parts.py)
usage: touch.py <corpus> <system> ...
"""

import sys

import numpy as np
import torch
from kit import fk_model, joints, split
from parts import outputs

from slp.evaluation.metrics import _pairwise_jpe, dtw_path


@torch.no_grad()
def hands(fk, x):
    """body [T,12,3], least distance between the hands [T], distance of the wrists [T]"""
    b, h = joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
    a, c = h[:, 0] + b[:, 5, None], h[:, 1] + b[:, 6, None]
    return b.numpy(), torch.cdist(a, c).flatten(1).min(1)[0].numpy(), (b[:, 5] - b[:, 6]).norm(dim=-1).numpy()


def held(d):
    return min(max(d[i : i + 3]) for i in range(max(1, len(d) - 2)))


def main(c, *names):
    torch.set_num_threads(6)
    va, fk = split(c), fk_model("cpu")
    G = [hands(fk, x) for x in va.targets]
    print(f"{'':44s}{'clips':>7}{'found':>8}{'right':>8}{'frames':>9}{'found':>8}{'right':>8}{'F1':>7}{'wrists':>9}{'found':>8}{'right':>8}")
    for name in ("GT", *names):
        y = outputs(c, name, va)
        t = np.zeros(4)
        A, B = [], []
        for i in sorted(y):
            b, d, w = G[i] if name == "GT" else hands(fk, y[i])
            p, q = dtw_path(_pairwise_jpe(b, G[i][0])) if name != "GT" else (np.arange(len(d)),) * 2
            u, v = d[p] < 0.05, G[i][1][q] < 0.05
            t += [(u & v).sum(), v.sum(), u.sum(), len(u)]
            A.append((held(d) < 0.05, held(w) < 0.15))
            B.append((held(G[i][1]) < 0.05, held(G[i][2]) < 0.15))
        A, B = np.array(A), np.array(B)
        n, hit, m = A.sum(0), (A & B).sum(0), B.sum(0)
        r, s = t[0] / max(1, t[1]), t[0] / max(1, t[2])
        print(f"{name:44s}{n[0]:7d}{100 * hit[0] / m[0]:8.1f}{100 * hit[0] / max(1, n[0]):8.1f}{100 * t[2] / t[3]:9.1f}{100 * r:8.1f}{100 * s:8.1f}{200 * r * s / max(1e-9, r + s):7.1f}{n[1]:9d}{100 * hit[1] / m[1]:8.1f}{100 * hit[1] / max(1, n[1]):8.1f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
