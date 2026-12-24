"""Hand DTW of the left and the right hand, clips grouped by how often the reference has no left hand. (CPU)

usage: hand_by_missing.py <corpus> <system> [...]        systems as in parts.outputs
"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import pack, split
from parts import outputs

EDGE = [0, 1e-9, 0.2, 0.5, 1.01]
NAME = ["never", "up to 20 %", "20-50 %", "over 50 %"]


def hands(p, t):
    from slp.evaluation.metrics import dtw_cost, pairwise_part_cost
    from slp.evaluation.smplx_fk import default_fk

    torch.set_num_threads(1)
    a, b = default_fk()(np.asarray(p, np.float32)), default_fk()(np.asarray(t, np.float32))
    return [dtw_cost(pairwise_part_cost(a[k], b[k], None, "root"))[0] for k in (1, 2)]


def main(c, *names):
    sp, d = split(c), pack(c, "val")
    miss = np.array([1 - d["ok"][a:b, 0].float().mean().item() for a, b in zip(d["off"][:-1], d["off"][1:])])
    group = np.digitize(miss, EDGE) - 1
    print(c, "clips per group", dict(zip(NAME, np.bincount(group, minlength=4).tolist())))
    for a in names:
        z = outputs(c, a, sp)
        r = np.array(Parallel(8)(delayed(hands)(z[i], sp.targets[i]) for i in range(len(sp.targets))))
        print(f"{a:28s} left " + " ".join(f"{r[group == g, 0].mean():6.2f}" for g in range(4)) + f" | all {r[:, 0].mean():.2f}   right " + " ".join(f"{r[group == g, 1].mean():6.2f}" for g in range(4)) + f" | all {r[:, 1].mean():.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
