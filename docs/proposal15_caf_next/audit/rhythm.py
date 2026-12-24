"""Rhythm and two-hand coordination on every validation clip. (CPU)

Strokes are wrist-speed peaks after a 3-frame smoothing, with prominence 25 % of the clip's 90th
percentile speed; the same detector and fps are applied to both sides. Hold = speed below 20 % of
that percentile for at least three frames.
"""

import sys

import numpy as np
import pandas as pd
import torch
from common import NAMES, OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, _fast_dtw_path, cost, norm, state
from scipy.signal import find_peaks

FK = None


def speed(b):
    w = b[:, 5:7] - b[:, :1]
    k = np.ones(3) / 3
    w = np.stack([[np.convolve(np.pad(w[:, s, a], 1, "edge"), k, "valid") for a in range(3)] for s in range(2)]).transpose(2, 0, 1)
    return 100 * norm(np.diff(w, axis=0)), w


def one(x, y, fps, i):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    with torch.no_grad():
        p, g = state(FK, x), state(FK, y)
    r = dict(idx=i)
    ref = None
    for tag, s in (("g", g), ("p", p)):
        v, w = speed(s[0])
        v = v * fps  # cm/s
        ref = ref or [max(5.0, np.percentile(v[:, a], 90)) for a in range(2)]
        for a, n in enumerate("LR"):
            pk = find_peaks(v[:, a], prominence=0.25 * ref[a], distance=3)[0]
            low = v[:, a] < 0.2 * ref[a]
            run = np.diff(np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))).tolist()[::2]
            r[f"{tag}_stroke_{n}"] = len(pk) / (len(v) / fps)
            r[f"{tag}_peak_{n}"] = v[pk, a].mean() if len(pk) else np.nan
            r[f"{tag}_hold_{n}"] = sum(k for k in run if k >= 3) / len(v)
            u = w[:, a] - w[:, a].mean(0)
            r[f"{tag}_path_{n}"] = v[:, a].sum() / fps
        c = np.corrcoef(v[:, 0], v[:, 1])[0, 1]
        r[f"{tag}_sync"] = c
        # Mirror symmetry of the two hands, 1 for perfectly mirrored paths
        a, b = np.diff(w[:, 0], axis=0) * [-1, 1, 1], np.diff(w[:, 1], axis=0)
        r[f"{tag}_mirror"] = (a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())
        dom = v[:, 1].sum() / v.sum()
        r[f"{tag}_right_share"] = dom
        r[f"{tag}_up2"] = ((w[:, :, 1] > -0.35).all(1)).mean()
    # Hold targets: is the truth missed more when the true hand is still than when it moves?
    a, j = _fast_dtw_path(cost(p[0], g[0]))
    v, _ = speed(g[0])
    v = np.r_[v, v[-1:]]
    e = 100 * norm((p[0][a, 5:7] - p[0][a, :1]) - (g[0][j, 5:7] - g[0][j, :1]))
    for s, n in enumerate("LR"):
        q = v[j, s]
        up = g[0][j, 5 + s, 1] - g[0][j, 0, 1] > -0.35
        m = up & (q <= np.percentile(v[:, s], 30))
        k = up & (q >= np.percentile(v[:, s], 70))
        r[f"hold_err_{n}"], r[f"move_err_{n}"] = (e[m, s].mean() if m.any() else np.nan), (e[k, s].mean() if k.any() else np.nan)
    return r


def main(c):
    va, p = split(c), load(f"{c}_free")
    fps = 24 if c == "how2sign" else 25
    rows = Parallel(n_jobs=8)(delayed(one)(p[i], va.targets[i], fps, i) for i in range(len(va.inputs)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{c}_rhythm.csv", index=False)
    m = df.mean()
    t = pd.DataFrame({k[2:]: dict(gt=m[k], v23=m["p_" + k[2:]], corr=df[[k, "p_" + k[2:]]].corr().iloc[0, 1]) for k in m.index if k.startswith("g_")}).T
    print(c)
    print(t.round(3).to_string())
    print(m[[k for k in m.index if "_err_" in k]].round(2).to_dict())


if __name__ == "__main__":
    for c in sys.argv[1:] or NAMES:
        main(c)
