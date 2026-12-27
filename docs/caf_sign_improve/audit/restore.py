"""An average moves less than each of the motions it is the average of. Is it better to give the arms their size back, or to hold less of
the estimate? The slow part (below the border) of shoulders, elbows and wrists is stretched around the mean posture of the clip. (CPU)

usage: restore.py <corpus> <system in pred/> <border in Hz> <factor> ...      writes <system>_x<factor>"""

import sys

import kit
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from methods.articulator_flow.transport import slower

ARMS = range(4, 10)


def stretched(fk, x, hz, by):
    """poses [T,133]: every arm joint turns `by` times as far from its mean rotation, as far as it does so slowly"""
    a = kit.angles(fk, x)
    for j in ARMS:
        u = slice(3 * j, 3 * j + 3)
        r = R.from_rotvec(a[:, u])
        mean = r.mean()
        v = (mean.inv() * r).as_rotvec()
        s = slower(torch.from_numpy(v)[None], torch.ones(1, len(v), dtype=torch.bool), hz)[0].numpy() if hz else v
        a[:, u] = (mean * R.from_rotvec(v + (by - 1) * s)).as_rotvec()
    return kit.numbers(fk, a)


if __name__ == "__main__":
    c, name, hz, *factors = sys.argv[1:]
    A = np.load(f"outputs/caf_improve/pred/{c}_{name}.npz")
    S = kit.Scorer(c)
    for q in factors:
        out = [stretched(S.fk, A[str(i)], float(hz), float(q)) for i in range(len(A.files))]
        S(f"{name}_x{q}", out)
        np.savez(f"outputs/caf_improve/pred/{c}_{name}_x{q}.npz", **{str(i): x for i, x in enumerate(out)})
