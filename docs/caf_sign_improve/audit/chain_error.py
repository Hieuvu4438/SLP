"""Error of the arms, of the way the palms face and of the shape of the fingers, each seen from the part that carries it, on one
path for the whole person, in units of the distance between two different sentences of the training clips: 1 = another sentence. (CPU, validation)
The mean along the path, not the sum: a short clip gains nothing. The same parts as --loss chain (losses.py).
usage: chain_error.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs; also "mean motion", "another sentence")"""

import sys

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs

from methods.articulator_flow.geometry import extract_chereme_state, unpack_chereme_state
from methods.articulator_flow.losses import chain, chance
from methods.articulator_flow.objectives import _fast_dtw_path, _pairwise_l2
from slp.evaluation.smplx_fk import default_fk

c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
va = split(c)


def control(name):
    """another sentence = the real clip of a random other sentence; mean motion = 500 training clips averaged at the same relative moment"""
    rng, T = np.random.default_rng(1), va.targets
    if name == "another sentence":
        text = [x["text"] for x in va.inputs]
        return {i: T[rng.choice([k for k in rng.integers(len(text), size=20) if text[k] != text[i]])] for i in range(len(text))}
    tr = split(c, "train")
    at = lambda p, n: np.asarray(p, np.float32)[np.linspace(0, len(p) - 1, n).round().astype(int)]
    m = np.mean([at(tr.targets[i], 200) for i in rng.permutation(len(tr.inputs))[:500]], 0)
    return {i: at(m, len(T[i])) for i in range(len(T))}


Z = {n: control(n) if n in ("another sentence", "mean motion") else outputs(c, n, va) for n in names}
torch.set_num_threads(1)
train = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
unit = chance(train["state3d"], train["texts"], unpack_chereme_state, np.random.default_rng(0))
del train
print(c, "two sentences are apart by", {k: round(v, 4) for k, v in unit.items()}, flush=True)


def parts_of(p):
    j, l, r = (v[None].float() for v in default_fk()(np.asarray(p, np.float32)))
    return {k: [x.half() for x in v] for k, v in chain(extract_chereme_state(j, l, r)).items()}


def one(p, q):
    cost = {k: (sum(_pairwise_l2(x.float(), y.float())[0] for x, y in zip(p[k], q[k])) / len(p[k]) / unit[k]).double().numpy() for k in unit}
    i, j = _fast_dtw_path(np.ascontiguousarray(sum(cost.values())))
    return [v[i, j].mean() for v in cost.values()]


ids = sorted(set.intersection(*[set(z) for z in Z.values()]))
if many:
    ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
run, first = Parallel(n_jobs=6), None
real = run(delayed(parts_of)(va.targets[i]) for i in ids)
k = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))
for n in names:
    r = np.array(run(delayed(one)(p, q) for p, q in zip(run(delayed(parts_of)(Z[n][i]) for i in ids), real)))
    r = np.concatenate([r, r.mean(1, keepdims=True)], 1)
    show = "  ".join(f"{q} {v:.3f}" for q, v in zip((*unit, "all"), r.mean(0)))
    if first is None:
        first, more = r, ""
    else:
        d = r - first
        more = "   against the first: " + "  ".join(f"{q} {v.mean():+.3f} [{np.percentile(v[k].mean(1), 2.5):+.3f}, {np.percentile(v[k].mean(1), 97.5):+.3f}]" for q, v in zip((*unit, "all"), d.T))
    print(f"{c} {n:28s} {show}{more}", flush=True)
