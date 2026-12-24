"""Seed variation against signer variation, and does the solver matter? (CPU)"""

import collections
import sys

import numpy as np
import pandas as pd
import torch
from common import NAMES, OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, _fast_dtw_path, cost, measure, norm, state

FK = None
KEYS = ("body", "hand", "body_step", "hand_step", "wrist", "so3", "tip", "amp", "shape_amp", "speed")


def st(x):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    with torch.no_grad():
        return state(FK, x)


def dist(p, g):
    """Mean wrist (cm), palm (deg), fingertip (cm) gap on the body DTW path."""
    i, j = _fast_dtw_path(cost(p[0], g[0]))
    w = 100 * norm((p[0][i, 5:7] - p[0][i, :1]) - (g[0][j, 5:7] - g[0][j, :1])).mean()
    r = np.degrees(np.arccos((((p[3][i] * g[3][j]).sum((-2, -1)) - 1) / 2).clip(-1, 1)))
    t = 100 * norm(p[2][i][:, :, 4::4] - g[2][j][:, :, 4::4]).mean(-1)
    ok = p[4][i] & g[4][j]
    return w, r[ok].mean() if ok.any() else np.nan, t[ok].mean() if ok.any() else np.nan


def clip(i, draws, odes, s2, gt):
    g = st(gt)
    d = [st(x) for x in draws]
    for x in d:
        x[4][:] = True
    pair = np.array([dist(d[a], d[b]) for a in range(4) for b in range(a + 1, 4)])
    rows = [dict(idx=i, kind="between_draws", wrist=pair[:, 0].mean(), so3=pair[:, 1].mean(), tip=pair[:, 2].mean())]
    m = [measure(x, g) for x in d]
    rows.append(dict(idx=i, kind="draw0", **{k: m[0][k] for k in KEYS}))
    rows.append(dict(idx=i, kind="mean_of_8", **{k: np.mean([q[k] for q in m]) for k in KEYS}))
    rows.append(dict(idx=i, kind="best_of_8", **{k: min(q[k] for q in m) for k in KEYS[:7]}))
    avg = np.mean(draws, 0)
    rows.append(dict(idx=i, kind="average_of_8", **{k: v for k, v in measure(st(avg.astype(np.float32)), g).items() if k in KEYS}))
    for k, x in odes.items():
        rows.append(dict(idx=i, kind=f"ode{k}", **{q: v for q, v in measure(st(x), g).items() if q in KEYS}))
    if s2 is not None:
        a, b = st(s2[0]), st(s2[1])
        a[4][:] = b[4][:] = True
        w = dist(a, b)
        rows.append(dict(idx=i, kind="between_draws_stage2", wrist=w[0], so3=w[1], tip=w[2]))
        rows.append(dict(idx=i, kind="stage2", **{q: v for q, v in measure(a, g).items() if q in KEYS}))
    return rows


def main(c):
    va = split(c)
    d = [load(f"{c}_draw{k}") for k in range(8)]
    o = {k: load(f"{c}_ode{k}") for k in (1, 2, 3)}
    try:
        s = [load(f"{c}_s2draw{k}") for k in range(2)]
    except FileNotFoundError:
        s = None
    ids = list(d[0])
    rows = Parallel(n_jobs=8)(
        delayed(clip)(i, [x[i] for x in d], {k: x[i] for k, x in o.items()}, [x[i] for x in s] if s else None, va.targets[i]) for i in ids
    )
    # Two people signing the same validation sentence
    group = collections.defaultdict(list)
    for i, x in enumerate(va.inputs):
        group[x["text"]].append(i)
    pairs = [v[:2] for v in group.values() if len(v) > 1]
    hum = Parallel(n_jobs=8)(delayed(lambda a, b: dist(st(a), st(b)))(va.targets[p], va.targets[q]) for p, q in pairs)
    rows = [r for x in rows for r in x] + [dict(idx=p[0], kind="between_signers", wrist=h[0], so3=h[1], tip=h[2]) for p, h in zip(pairs, hum)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{c}_draws.csv", index=False)
    print(c, "pairs", len(pairs))
    print(df.groupby("kind", sort=False).mean().drop(columns="idx").round(3).to_string())


if __name__ == "__main__":
    for c in sys.argv[1:] or NAMES:
        main(c)
