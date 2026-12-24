"""Every stored validation output scored the same way: SOKE DTW, sign recall, amplitude, speed. (CPU)

usage: systems.py <corpus> <system> [...]      names as in parts.outputs
"""

import sys

import numpy as np
from kit import Scorer, fk_model
from parts import outputs


def main(c, *names):
    from common import split

    fk, sp = fk_model(), split(c)
    for name in names:
        p = outputs(c, name, sp)
        ids = sorted(p)
        S = Scorer(c, fk, None if len(ids) == len(sp.inputs) else ids)
        S("sys_" + name, [np.asarray(p[i], np.float32) for i in ids], dict(n=len(ids)))


if __name__ == "__main__":
    main(*sys.argv[1:])
