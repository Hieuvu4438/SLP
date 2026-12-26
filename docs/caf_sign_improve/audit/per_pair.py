"""DTW-JPE beside the mean error of a matched pair of frames, which a shorter clip cannot lower. (CPU, validation)

DTW-JPE is a sum along the path: an output that is 0.64 x as long meets fewer pairs. The same path divided by its number of pairs
is an error in centimetres. The official sum stays the main number; this one is shown next to it with the ratio of the lengths.
usage: per_pair.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs)    -> outputs/caf_improve/per_pair.json"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from slp.evaluation.metrics import dtw_cost, pairwise_part_cost
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va = split(c)
Z = {n: outputs(c, n, va) for n in names}
ids = [i for i in range(len(va.inputs)) if all(i in z for z in Z.values())]
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
torch.set_num_threads(1)


def score(p, t):
    fk = default_fk()
    (gj, gl, gr), (rj, rl, rr) = fk(np.asarray(p)), fk(np.asarray(t))
    r = [dtw_cost(pairwise_part_cost(a, b, k, "root")) for a, b, k in ((gj, rj, UPPER_BODY_IDX), (gl, rl, None), (gr, rr, None))]
    return r[0][0], (r[1][0] + r[2][0]) / 2, 100 * r[0][0] / r[0][1], 50 * (r[1][0] / r[1][1] + r[2][0] / r[2][1]), len(p), len(t)


F, first = Path("outputs/caf_improve/per_pair.json"), None
for n in names:
    r = np.array(Parallel(n_jobs=6)(delayed(score)(Z[n][i], va.targets[i]) for i in ids))
    first = r if first is None else first
    m = r.mean(0)
    k = np.random.default_rng(0).integers(len(r), size=(4000, len(r)))
    d = [(lambda v: f"{v.mean():+.2f} [{np.percentile(v[k].mean(1), 2.5):+.2f}, {np.percentile(v[k].mean(1), 97.5):+.2f}]")(r[:, q] - first[:, q]) for q in (2, 3)]
    print(f"{c} {n}, {len(ids)} clips: length {r[:, 4].sum() / r[:, 5].sum():.3f}; DTW-JPE Body {m[0]:.3f} Hand {m[1]:.3f}; per pair of frames Body {m[2]:.2f} cm Hand {m[3]:.2f} cm; against {names[0]}: {d[0]} {d[1]}", flush=True)
    T = json.loads(F.read_text()) if F.exists() else {}
    T[f"{c}/{n}"] = dict(clips=len(ids), length=r[:, 4].sum() / r[:, 5].sum(), body=m[0], hand=m[1], body_cm=m[2], hand_cm=m[3])
    F.write_text(json.dumps(T, indent=1))
