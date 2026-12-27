"""Which part of the body makes one system less like real motion than another? The parts of the second system, stretched to the
length of the first one, are put into it. (processor) usage: swap_parts.py <corpus> <first> <second>    (names as caf:<...>)
writes <corpus>_swap_<part>.npz; then: lively.py <corpus> caf:swap_arms ..."""

import sys

import numpy as np

PARTS = dict(arms=[*range(24)], wrists=[*range(24, 30)], fingers=[*range(30, 120)], face=[*range(120, 133)], hands=[*range(24, 120)])
D = "outputs/caf_improve/pred"

if __name__ == "__main__":
    c, a, b = sys.argv[1:4]
    A, B = (np.load(f"{D}/{c}_{x.removeprefix('caf:')}.npz") for x in (a, b))
    for part, ch in PARTS.items():
        out = {}
        for k in A.files:
            x, y = A[k].copy(), B[k]
            t = np.linspace(0, len(y) - 1, len(x))
            i = np.minimum(t.astype(int), len(y) - 2)
            w = (t - i)[:, None]
            x[:, ch] = ((1 - w) * y[i] + w * y[i + 1])[:, ch]
            out[k] = x.astype(np.float32)
        np.savez_compressed(f"{D}/{c}_swap_{part}.npz", **out)
    print("written", list(PARTS))
