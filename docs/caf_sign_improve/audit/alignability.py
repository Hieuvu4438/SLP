"""Is the output nearer to the real clip of its own sentence than to real clips of other sentences? (CPU, validation)

Frame-level alignability of Hong and Kosecka (arXiv 2606.01643, appendix G): both motions at 100 frames, 44 upper-body joints
relative to the pelvis, the MEAN frame distance along the best DTW path, divided by the same distance to unrelated sentences.
1 = chance. A shorter clip gains nothing, and a motion that suits every sentence (the mean) gains nothing either.
Two views are added: arms (shoulders, elbows, wrists from the neck) and hands (21 joints of each hand from its wrist).
"human" = the real clip of the same sentence by another clip of train or validation, where there is one.
usage: alignability.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs, + *1.1 = drawn away from its mean pose)   -> outputs/caf_improve/alignability.json"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from slp.evaluation.metrics import dtw_cost
from slp.evaluation.smplx_fk import default_fk

c, many, names, OTHERS = sys.argv[1], int(sys.argv[2]), sys.argv[3:], 8
BODY, FINGERS = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], list(range(25, 55))
va, rng = split(c), np.random.default_rng(0)
Z = {}
for n in (n for n in names if n != "human"):  # name*1.1 = every clip drawn away from its own mean pose by this factor (control)
    name, _, f = n.partition("*")
    Z[n] = {i: np.asarray(x, np.float32) if not f else np.asarray(x, np.float32).mean(0) + float(f) * (np.asarray(x, np.float32) - np.asarray(x, np.float32).mean(0)) for i, x in outputs(c, name, va).items()}
if "human" in names:
    tr, key = split(c, "train"), lambda t: " ".join(t.split())
    by = {}
    for sp, w in ((tr, 0), (va, 1)):
        for i, x in enumerate(sp.inputs):
            by.setdefault(key(x["text"]), []).append((w, i))
    words = lambda t: len(t) if c == "csl" else len(t.split())
    Z["human"] = {}
    for i, x in enumerate(va.inputs):
        q = [o for o in by[key(x["text"])] if o != (1, i)]
        if q and words(x["text"]) >= 5:
            w, j = q[rng.integers(len(q))]
            Z["human"][i] = (tr, va)[w].targets[j]
torch.set_num_threads(1)


def views(p):
    j, l, r = (v.double().numpy() for v in default_fk()(np.asarray(p)[np.linspace(0, len(p) - 1, 100).round().astype(int)]))
    return [(j[:, BODY + FINGERS] - j[:, :1]).reshape(100, -1), (j[:, [16, 17, 18, 19, 20, 21]] - j[:, 12:13]).reshape(100, -1), np.concatenate([l - l[:, :1], r - r[:, :1]], 1).reshape(100, -1)]


def far(a, b):
    v, n = dtw_cost(np.sqrt(np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0)))
    return v / n


def ratio(p, own, others):
    """per view: % of the distance to others, then the distance itself: to the own clip, to the others"""
    a, b = [far(x, o) for x, o in zip(p, own)], [np.mean([far(x, q[k]) for q in others]) for k, x in enumerate(p)]
    return [100 * u / v for u, v in zip(a, b)] + a + b


ids = sorted(set.intersection(*[set(z) for n, z in Z.items() if n != "human"]))
if many:
    ids = sorted(rng.permutation(ids)[:many].tolist())
run = Parallel(n_jobs=8)
real = dict(zip(ids, run(delayed(views)(va.targets[i]) for i in ids)))
other = {i: [real[ids[k]] for k in rng.choice([k for k in range(len(ids)) if ids[k] != i and va.inputs[ids[k]]["text"] != va.inputs[i]["text"]], OTHERS, replace=False)] for i in ids}
F, first = Path("outputs/caf_improve/alignability.json"), None
for n in names:
    mine = [i for i in ids if i in Z[n]]
    if len(mine) < 5:
        print(f"{c} {n}: only {len(mine)} clips")
        continue
    r = np.array(run(delayed(ratio)(v, real[i], other[i]) for i, v in zip(mine, run(delayed(views)(Z[n][i]) for i in mine))))
    k = np.random.default_rng(0).integers(len(r), size=(4000, len(r)))
    span = lambda v: f"{v.mean():.1f} [{np.percentile(v[k].mean(1), 2.5):.1f}, {np.percentile(v[k].mean(1), 97.5):.1f}]"
    print(f"{c} {n}, {len(mine)} clips: % of the distance to other sentences: upper body {span(r[:, 0])}  arms {span(r[:, 1])}  hands {span(r[:, 2])}  | own, other in m: {r[:, 3].mean():.3f} {r[:, 6].mean():.3f}  {r[:, 4].mean():.3f} {r[:, 7].mean():.3f}  {r[:, 5].mean():.3f} {r[:, 8].mean():.3f}", flush=True)
    if first is None:
        first = (n, dict(zip(mine, r)))
    else:
        both = [q for q in mine if q in first[1]]
        d = np.array([first[1][q] for q in both]) - np.array([dict(zip(mine, r))[q] for q in both])
        k = np.random.default_rng(0).integers(len(d), size=(4000, len(d)))
        print("    " + first[0] + " minus this: " + "  ".join(f"{d[:, q].mean():+.1f} [{np.percentile(d[k, q].mean(1), 2.5):+.1f}, {np.percentile(d[k, q].mean(1), 97.5):+.1f}]" for q in range(3)), flush=True)
    T = json.loads(F.read_text()) if F.exists() else {}
    T[f"{c}/{n}"] = dict(clips=len(mine), upper=r[:, 0].mean(), arms=r[:, 1].mean(), hands=r[:, 2].mean(), own=r[:, 3:6].mean(0).tolist(), others=r[:, 6:].mean(0).tolist())
    F.write_text(json.dumps(T, indent=1))
