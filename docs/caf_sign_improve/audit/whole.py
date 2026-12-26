"""Which joints are in the column DTW-JPE (All) of SEEL? Candidates measured on the released MaDiS motions. (CPU, validation)

SEEL: "pelvis-relative whole-body error across body, hand, and facial keypoints"; MaDiS in its table (test): All / Body = 1.89
(PHOENIX), 1.99 (CSL), 1.91 (How2Sign). A definition is taken only if it gives these three ratios on MaDiS's validation motions.
usage: whole.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs)"""

import sys

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from slp.evaluation.metrics import dtw_cost, pairwise_part_cost
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va = split(c)
ids = np.arange(len(va.inputs)) if many == 0 else np.sort(np.random.default_rng(0).permutation(len(va.inputs))[:many])
body, hands, face, ends = list(UPPER_BODY_IDX), [*range(25, 55), *range(66, 76)], list(range(76, 144)), list(range(55, 60))
J55, inner, tips = list(range(55)), list(range(25, 55)), list(range(66, 76))
DEF = {
    "Body": body,
    "all 144": None,
    "55 joints": J55,
    "55 + tips": J55 + tips,
    "55 + nose, eyes, ears": J55 + ends,
    "55 + 51 face": J55 + face[:51],
    "55 + tips + 51 face": J55 + tips + face[:51],
    "137 of SMPLer-X": [*range(0, 22), *range(55, 66), *range(26, 55), *tips, *face, 22],
    "body + inner hands + 51 face": body + inner + face[:51],
    "body + hands + 51 face": body + hands + face[:51],
    "body + inner hands + jaw, eyes + 51 face": body + inner + [22, 23, 24] + face[:51],
    "upper 14 + hands + nose, eyes, ears": body + hands + ends,
    "face": face,
    "hands": hands,
}


def score(p, t):
    fk = default_fk()
    gj, rj = fk(np.asarray(p))[0], fk(np.asarray(t))[0]
    return [dtw_cost(pairwise_part_cost(gj, rj, k, "root"))[0] for k in DEF.values()]


torch.set_num_threads(1)
for name in names:
    z = outputs(c, name, va)
    use = [i for i in ids if i in z]
    r = np.array(Parallel(n_jobs=6)(delayed(score)(z[i], va.targets[i]) for i in use))
    m = r.mean(0)
    print(f"{c} {name}, {len(use)} clips: " + "; ".join(f"{k} {v:.2f} (x {v / m[0]:.2f})" for k, v in zip(DEF, m)), flush=True)
