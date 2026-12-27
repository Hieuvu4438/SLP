"""Which joints does the transport have to carry? Every group of joints is given back to the estimate in turn, all others stay as carried;
what the error then loses and the realism (lively.py) then loses is the price and the use of carrying that group. (CPU)
usage: carried_parts.py <corpus> <estimate in pred/> <carried in pred/> <group>[+<group>...] ...     writes <carried>_not-<groups>"""

import sys

import kit
import numpy as np

GROUPS = dict(trunk=slice(0, 12), arms=slice(12, 24), wrists=slice(24, 30), fingers=slice(30, 120), face=slice(120, 133))  # neck, collars, head | shoulders, elbows | palms

if __name__ == "__main__":
    c, start, end, *asks = sys.argv[1:]
    A, B = (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (start, end))
    S = kit.Scorer(c)
    for q in asks:
        out = [B[str(i)].copy() for i in range(len(B.files))]
        for i, x in enumerate(out):
            for g in q.split("+"):
                x[:, GROUPS[g]] = A[str(i)][:, GROUPS[g]]
        S(f"{end}_not-{q}", out)
        np.savez(f"outputs/caf_improve/pred/{c}_{end}_not-{q}.npz", **{str(i): x for i, x in enumerate(out)})
