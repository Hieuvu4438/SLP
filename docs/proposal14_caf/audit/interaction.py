"""Independent checks on proximity, finger placement and event timing on all val IDs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from probes import KinemaSMPLX, _fast_dtw_path, cost, norm, split, state


def closest(d):
    return np.lib.stride_tricks.sliding_window_view(d, 3).max(1).min() * 100


def events(s, mask):
    b, h, c, r, v, f = s
    w = b[:, 5:7] - b[:, :1]
    tips = h[:, :, 4::4] + w[:, :, None]
    pair = norm(tips[:, 0, :, None] - tips[:, 1, None]).min((1, 2))
    nose = norm(tips - (b[:, -1] - b[:, 0])[:, None, None]).min(2)
    if mask:
        pair[~v.all(1)] = np.inf
        nose[~v] = np.inf
    gap = norm(w[:, 0] - w[:, 1])
    # Window starts on a normalized grid for a second, timing-sensitive check.
    t = np.linspace(0, 1, len(b))[1:-1]
    active = np.lib.stride_tricks.sliding_window_view(gap, 3).max(1) < 0.15
    return closest(pair), min(map(closest, nose.T)), t[active], gap


def compare(p, g):
    pt, pn, pe, pg = events(p, False)
    gt, gn, ge, gg = events(g, True)
    i, j = _fast_dtw_path(cost(p[0], g[0]))

    def parts(s, t):
        b, h, c, r, v, f = s
        w = b[t, 5:7] - b[t, :1]
        return w[:, :, None], h[t, :, 4::4], c[t, :, 4::4], r[t].swapaxes(-1, -2)

    wp, hp, cp, rp = parts(p, i)
    wg, hg, cg, rg = parts(g, j)
    mask = g[4][j]

    def error(x):
        return norm(x[mask]).mean() * 100 if mask.any() else np.nan

    return dict(
        gtip=gt,
        ptip=pt,
        gnose=gn,
        pnose=pn,
        timed=bool(len(pe) and len(ge) and np.min(abs(pe[:, None] - ge)) <= 0.10),
        peak_gt=100 * np.quantile(gg, 0.95),
        peak_pred=100 * np.quantile(pg, 0.95),
        min_gt=100 * gg.min(),
        min_pred=100 * pg.min(),
        raw=error(wp + hp - wg - hg),
        fix_w=error(hp - hg),
        fix_rot=error(wp + cp @ rg - wg - hg),
        fix_shape=error(wp + cg @ rp - wg - hg),
        fix_both=error(cp @ rg - hg),
        check=error(cp @ rp - hp),
    )


@torch.no_grad()
def run(folder, corpus):
    torch.set_num_threads(2)
    fk = KinemaSMPLX().eval()
    sp = split(corpus)
    poses = np.load(folder / f"{corpus}_free.npz")
    rows = [
        dict(idx=i, **compare(state(fk, poses[str(i)]), state(fk, sp.targets[i])))
        for i in range(len(sp.inputs))
    ]
    df = pd.DataFrame(rows)
    assert df.check.max() < 0.001
    df.to_csv(folder / f"{corpus}_interaction.csv", index=False)
    print(corpus, df.mean())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
