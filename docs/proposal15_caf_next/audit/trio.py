"""CSL train sentences with three signers: is V23 wrong where signers agree? (CPU)

Signers A and B define agreement for every aligned frame and articulator. The third signer C is
the human control, so chance agreement between A and B affects the human and V23 rows equally.
Frames follow the body DTW path to A. V23 was trained on these sentences, so this favours V23.
"""

import collections

import numpy as np
import pandas as pd
import torch
from common import OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, _fast_dtw_path, cost, norm, state

FK = None


def signer(name):
    return name.split("_")[1]


def feat(x):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    with torch.no_grad():
        b, h, c, r, v, _ = state(FK, x)
    return b, b[:, 5:7] - b[:, :1], r, c


def dist(p, q, a, j):
    """place cm, palm deg, fingertip cm for both hands -> [K, 2, 3]"""
    m = np.einsum("tsij,tsij->ts", p[2][a], q[2][j])
    return np.stack([100 * norm(p[1][a] - q[1][j]), np.degrees(np.arccos(((m - 1) / 2).clip(-1, 1))), 100 * norm(p[3][a] - q[3][j])[..., 4::4].mean(-1)], -1)


def onto(p, ref):
    """Mean distance to every frame of ref along the body DTW path -> [T_ref, 2, 3]"""
    a, j = _fast_dtw_path(cost(p[0], ref[0]))
    d = dist(p, ref, a, j)
    out, n = np.zeros((len(ref[0]), 2, 3)), np.bincount(j, minlength=len(ref[0]))
    np.add.at(out, j, d)
    return out / n[:, None, None]


def one(k, a, b, c, gens):
    a, b, c = feat(a), feat(b), feat(c)
    ab = onto(b, a)
    up = a[1][:, :, 1] > -0.35
    r = dict(clip=k, ab=ab, up=up, human=onto(c, a))
    for n, g in gens.items():
        r[n] = onto(feat(g), a)
    return r


def main():
    tr = split("csl", "train")
    by = collections.defaultdict(list)
    for i, x in enumerate(tr.inputs):
        by[x["text"]].append(i)
    v, s2, = load("csl_train300"), load("csl_s2train300")
    jobs = []
    for i in v:
        o = {}
        for j in by[tr.inputs[i]["text"]]:
            if signer(tr.inputs[j]["name"]) != signer(tr.inputs[i]["name"]):
                o.setdefault(signer(tr.inputs[j]["name"]), j)
        o = list(o.values())
        if len(o) >= 2:
            jobs.append((i, tr.targets[i], tr.targets[o[0]], tr.targets[o[1]], dict(v23=v[i], stage2=s2[i])))
    print("three-signer sentences", len(jobs), flush=True)
    rows = Parallel(n_jobs=8)(delayed(one)(*j) for j in jobs)
    out = []
    for q, name in enumerate(("place", "palm", "shape")):
        d = pd.DataFrame({k: np.concatenate([r[k][..., q][r["up"]] for r in rows]) for k in ("ab", "human", "v23", "stage2")})
        d["clip"] = np.concatenate([np.repeat(r["clip"], r["up"].sum()) for r in rows])
        d["level"] = pd.qcut(d.ab, 3, labels=["agree", "mid", "free"])
        for lv, g in d.groupby("level", observed=True):
            m = g.groupby("clip")[["human", "v23", "stage2"]].mean()
            rng = np.random.default_rng(0)
            bs = [(lambda z: z.v23.mean() / z.human.mean())(m.iloc[rng.integers(0, len(m), len(m))]) for _ in range(1000)]
            out.append(dict(articulator=name, level=lv, ab=g.ab.mean(), human=m.human.mean(), v23=m.v23.mean(), stage2=m.stage2.mean(), ratio=m.v23.mean() / m.human.mean(), lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975)))
    t = pd.DataFrame(out)
    t.to_csv(OUT / "csl_trio.csv", index=False)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
