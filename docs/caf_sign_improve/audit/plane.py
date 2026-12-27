"""Error in the image plane and in depth, per matched pair of frames on the path of the official DTW-JPE. (CPU, validation, diagnosis)

A second camera shows that the depth of the How2Sign references hardly follows the real one (methods/pseudo_gt/docs/06, test 2a). So an
error in depth there says little about a system. The path is that of the benchmark (all three axes); only its error is split:
plane = left-right and up-down, depth = towards the camera, in centimetres, clips count the same. moves = the same two numbers after the
mean offset of every joint over the path is taken away, which leaves the movement and forgives the posture of the signer.
usage: plane.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs)    -> outputs/caf_improve/plane_<corpus>.json"""

import json
import sys

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from slp.evaluation.metrics import dtw_cost, dtw_path, pairwise_part_cost  # noqa: F401
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va = split(c)
Z = {n: outputs(c, n, va) for n in names}
ids = [i for i in range(len(va.inputs)) if all(i in z for z in Z.values())]
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
torch.set_num_threads(1)
WRISTS = [20, 21]


def split_error(e):
    """e [P,J,3] -> mean length of its part in the image plane and of its part in depth, centimetres"""
    return [100 * np.linalg.norm(e[..., :2], axis=-1).mean(), 100 * np.abs(e[..., 2]).mean()]


def score(p, t):
    fk = default_fk()
    (gj, gl, gr), (rj, rl, rr) = (tuple(np.asarray(q, np.float64) for q in fk(np.asarray(x))) for x in (p, t))
    i, j = dtw_path(pairwise_part_cost(gj, rj, UPPER_BODY_IDX, "root"))
    e = (gj - gj[:, :1])[i] - (rj - rj[:, :1])[j]
    w = e[:, WRISTS]
    out = [*split_error(e[:, UPPER_BODY_IDX]), *split_error(w), *split_error(w - w.mean(0))]
    hands = []
    for g, r in ((gl, rl), (gr, rr)):
        i, j = dtw_path(pairwise_part_cost(g, r, None, "root"))
        hands.append(split_error((g - g[:, :1])[i] - (r - r[:, :1])[j]))
    return out + np.mean(hands, 0).tolist()


KEYS = ["body plane", "body depth", "wrists plane", "wrists depth", "wrists move plane", "wrists move depth", "hands plane", "hands depth"]
T = {}
for n in names:
    m = np.array(Parallel(n_jobs=4)(delayed(score)(Z[n][i], va.targets[i]) for i in ids))
    T[n] = dict(zip(KEYS, m.mean(0).tolist())) | dict(clips=len(ids))
    print(f"{c} {n:42s}", " ".join(f"{k} {v:.2f} |" for k, v in zip(KEYS, m.mean(0))), flush=True)
    with open(f"outputs/caf_improve/plane_{c}.json", "w") as f:
        json.dump(T, f, indent=1)
