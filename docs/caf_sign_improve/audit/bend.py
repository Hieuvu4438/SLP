"""Which errors reward bent fingers? The fingers of stored outputs are drawn towards the wrist or away from it, seen from the palm,
while the way the palm faces stays; every kind of error says how far it wants them. (CPU, diagnosis)

usage: bend.py <corpus> <clips> <output> ...      seen = the hand as the benchmark sees it (from the wrist, axes of the room);
shape = with both palms turned alike; both = their sum on one path. Joints in cm, mean along the path; 1.00 = as generated"""

import sys

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from methods.articulator_flow.geometry import extract_chereme_state
from methods.articulator_flow.objectives import _fast_dtw_path, _pairwise_l2
from slp.evaluation.smplx_fk import default_fk

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va = split(c)
torch.set_num_threads(1)
ids = sorted(np.random.default_rng(0).permutation(len(va.inputs))[: many or None].tolist())
BY = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1)
HANDS = (("lhand", "lhand_c", 0), ("rhand", "rhand_c", 1))


def state(p):
    j, l, r = (v[None].float() for v in default_fk()(np.asarray(p, np.float32)[::2]))
    return extract_chereme_state(j, l, r)


def one(p, q):
    x, y, out = state(p), state(q), np.zeros((len(BY), 3, 2))
    for k, by in enumerate(BY):
        for h, (seen, shape, _) in enumerate(HANDS):  # the palm frame has its origin at the wrist: scaling is the same in both views
            a = _pairwise_l2(by * x[seen].float(), y[seen].float())[0].double().numpy()
            b = _pairwise_l2(by * x[shape].float(), y[shape].float())[0].double().numpy()
            for m, cost in enumerate((a, b, a + b)):
                i, j = _fast_dtw_path(np.ascontiguousarray(cost))
                out[k, m, h] = 100 * cost[i, j].mean()
    return out


run = Parallel(n_jobs=6)
for name in names:
    z = outputs(c, name, va)
    got = np.mean(run(delayed(one)(z[i], va.targets[i]) for i in ids), 0)
    for m, label in enumerate(("seen", "shape", "both")):
        for h, side in enumerate(("left", "right")):
            v = got[:, m, h]
            a, b, _ = np.polyfit(BY, v, 2)
            print(f"{c} {name:22s} {label:5s} {side:5s} " + "  ".join(f"x{s:.2f} {q:.3f}" for s, q in zip(BY, v)) + f"   wants x {-b / (2 * a):.2f}", flush=True)
