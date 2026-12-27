"""The other knob between accurate and human: a share of the whole way from the estimate to the carried motion, on every joint and at
every speed alike. For squared error it is the best path there is (Freirich et al. 2021), so the border in Hz has to beat it. (CPU)
usage: straight_mix.py <corpus> <estimate in pred/> <carried in pred/> <share> ...      writes <carried>_mix<share>"""

import sys

import kit
import numpy as np

if __name__ == "__main__":
    c, start, end, *shares = sys.argv[1:]
    A, B = (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (start, end))
    S = kit.Scorer(c)
    for q in shares:
        out = [kit.between(S.fk, A[str(i)], B[str(i)], float(q)) for i in range(len(B.files))]
        S(f"{end}_mix{q}", out)
        np.savez(f"outputs/caf_improve/pred/{c}_{end}_mix{q}.npz", **{str(i): x for i, x in enumerate(out)})
