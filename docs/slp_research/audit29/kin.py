"""Joint positions of every stored validation output, once, in a memory folder. (CPU, validation only)

usage: kin.py <corpus> <system> ...      names as in docs/slp_redesign/audit/parts.outputs
The 12 body joints are neck, shoulders (1, 2), elbows (3, 4), wrists (5, 6), ears, eyes, nose: the wrists are [5:7], NOT the last two. Until 30/12 0:37 the
scripts of this folder took the last two (an eye and the nose) for the wrists, so the amplitudes and speeds in their older logs are those of the head.
-> /dev/shm/review29/<corpus>_<system>.npz: off, body [T, 12, 3] from the pelvis (the joints of DTW-JPE Body), hand [T, 2, 21, 3] from the wrist (Hands)
"""
import sys
from pathlib import Path

import kit
import numpy as np
from joblib import Parallel, delayed
from parts import outputs

HERE = Path("/dev/shm/review29")


def load(c, name):
    z = np.load(HERE / f"{c}_{name.replace(':', '_').replace(' ', '_')}.npz")
    return z["off"], z["body"], z["hand"], z["ids"]


def points(xs):
    import torch

    from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk
    torch.set_num_threads(1)
    fk = default_fk()
    out = []
    for x in xs:
        j, l, r = (np.asarray(a, np.float32) for a in fk(np.asarray(x)))
        out.append(((j - j[:, :1])[:, UPPER_BODY_IDX], np.stack([l - l[:, :1], r - r[:, :1]], 1)))
    return out


if __name__ == "__main__":
    c, names = sys.argv[1], sys.argv[2:]
    va = kit.split(c)
    HERE.mkdir(exist_ok=True)
    for n in names:
        P = outputs(c, n, va)
        ids = sorted(P)
        parts = [ids[k:k + 40] for k in range(0, len(ids), 40)]
        R = sum(Parallel(12)(delayed(points)([P[i] for i in q]) for q in parts), [])
        off = np.cumsum([0] + [len(b) for b, _ in R])
        np.savez(HERE / f"{c}_{n.replace(':', '_').replace(' ', '_')}.npz", ids=ids, off=off, body=np.concatenate([b for b, _ in R]), hand=np.concatenate([h for _, h in R]))
        print(c, n, len(ids), off[-1], flush=True)
