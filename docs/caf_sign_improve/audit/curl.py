"""Does a hand hedge by bending its fingers? (CPU, validation)

The benchmark compares the 21 joints of a hand from its wrist. Where a network is unsure which way the palm faces, the best
answer to that error is a short reach: bones cannot shrink, so the fingers bend. Asked here, on the best path of each hand:
  reach    mean distance wrist to fingertips, % of the real one           palm   angle between the palm frames, degrees
  shape    error of the fingers in the frame of the palm, mm per joint    joint  the error of the benchmark, mm per joint
and the reach where the palm is right (nearest third of the frames) and where it is wrong (farthest third).
usage: curl.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs)"""

import sys

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from methods.articulator_flow.geometry import palm_orthonormal_frame
from methods.articulator_flow.objectives import _fast_dtw_path
from slp.evaluation.smplx_fk import default_fk

c, many, names, TIPS = sys.argv[1], int(sys.argv[2]), sys.argv[3:], [4, 8, 12, 16, 20]
va = split(c)
Z = {n: outputs(c, n, va) for n in names}
torch.set_num_threads(1)


def hands(p):
    _, l, r = (v.double() for v in default_fk()(np.asarray(p, np.float32)))
    out = []
    for h in (l, r):
        h = h - h[:, :1]
        f = palm_orthonormal_frame(h.float()).double()
        out.append((h.numpy(), f.numpy(), (h @ f).numpy()))
    return out


def one(p, q):
    rows = []
    for (h, f, s), (H, F, S) in zip(p, q):
        d = np.sqrt(((h[:, None] - H[None]) ** 2).sum(-1)).mean(-1)
        i, j = _fast_dtw_path(np.ascontiguousarray(d))
        reach = lambda x: np.linalg.norm(x[:, TIPS], axis=-1).mean(-1)
        cos = (np.einsum("tab,tab->t", f[i], F[j]) - 1) / 2
        rows.append(np.stack([reach(h)[i], reach(H)[j], np.degrees(np.arccos(np.clip(cos, -1, 1))), 1000 * np.linalg.norm(s[i] - S[j], axis=-1).mean(-1), 1000 * d[i, j]], 1))
    return rows


ids = sorted(set.intersection(*[set(z) for z in Z.values()]))
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
run = Parallel(n_jobs=6)
real = run(delayed(hands)(va.targets[i]) for i in ids)
for n in names:
    got = run(delayed(one)(p, q) for p, q in zip(run(delayed(hands)(Z[n][i]) for i in ids), real))
    for side, name in enumerate(("left", "right")):
        a = np.concatenate([g[side] for g in got])
        lo, hi = np.percentile(a[:, 2], [33.3, 66.7])
        r = lambda m: 100 * a[m, 0].mean() / a[m, 1].mean()
        print(f"{c} {n:28s} {name:5s} reach {r(slice(None)):5.1f} %  (palm right {r(a[:, 2] <= lo):5.1f}, wrong {r(a[:, 2] >= hi):5.1f})  palm {a[:, 2].mean():5.1f} deg  shape {a[:, 3].mean():5.1f} mm  joint {a[:, 4].mean():5.1f} mm", flush=True)
