"""Which entries of the 12 body joints are the wrists? Range of motion of each in the real validation clips, and distance to the hand joints. (CPU)"""
import numpy as np
from kin import load

NAMES = ["neck", "l shoulder", "r shoulder", "l elbow", "r elbow", "l wrist", "r wrist", "l ear", "r ear", "l eye", "r eye", "nose"]
for c in ("csl", "phoenix", "how2sign"):
    o, b, h, ids = load(c, "GT")
    v = np.mean([np.linalg.norm(b[o[k]:o[k + 1]].std(0), axis=-1) for k in range(0, len(ids), 5)], 0)
    print(c, "  ".join(f"{i}:{n} {x * 100:.1f}" for i, (n, x) in enumerate(zip(NAMES, v))))
