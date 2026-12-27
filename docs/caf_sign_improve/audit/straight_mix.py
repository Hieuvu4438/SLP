"""The other knob between accurate and human: a share of the whole way from the estimate to the carried motion, on every joint and at
every speed alike. For squared error it is the best path there is (Freirich et al. 2021), so the border in Hz has to beat it. (CPU)
usage: straight_mix.py <corpus> <estimate in pred/> <carried in pred/> <share> ...      writes <carried>_mix<share>
       joints turn along the shortest way between the two rotations"""

import sys

import kit
import numpy as np
from scipy.spatial.transform import Rotation


def between(a, b, share):
    """[T,133]: 40 joints from neck to fingertips as axis-angle, then 13 numbers of the face -> share of the way from a to b"""
    n = 40 * 3
    ra, rb = (Rotation.from_rotvec(x[:, :n].reshape(-1, 3)) for x in (a, b))
    mid = (ra * Rotation.from_rotvec(share * (ra.inv() * rb).as_rotvec())).as_rotvec().reshape(len(a), n)
    return np.concatenate([mid, (1 - share) * a[:, n:] + share * b[:, n:]], 1).astype(np.float32)


if __name__ == "__main__":
    c, start, end, *shares = sys.argv[1:]
    A, B = (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (start, end))
    S = kit.Scorer(c)
    for q in shares:
        out = [between(A[str(i)], B[str(i)], float(q)) for i in range(len(B.files))]
        S(f"{end}_mix{q}", out)
        np.savez(f"outputs/caf_improve/pred/{c}_{end}_mix{q}.npz", **{str(i): x for i, x in enumerate(out)})
