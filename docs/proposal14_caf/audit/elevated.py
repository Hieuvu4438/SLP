"""Sensitivity to rest, clip edges, missing-hand fits and selection of threshold."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from probes import KinemaSMPLX, norm, split, state


def scan(s, ref):
    b, h, _, _, v, _ = s
    w = b[:, 5:7] - b[:, :1]
    t = np.linspace(0, 1, len(w))
    ok = (t >= 0.1) & (t <= 0.9) & (w[:, :, 1].min(1) > -0.35)
    if ref:
        ok &= v.all(1)
    tips = w[:, :, None] + h[:, :, 4::4]
    pair = norm(tips[:, 0, :, None] - tips[:, 1, None]).min((1, 2))
    d = norm(w[:, 0] - w[:, 1])

    def sustained(x):
        return (
            np.lib.stride_tricks.sliding_window_view(np.where(ok, 100 * x, np.inf), 3).max(1).min()
        )

    return np.array([sustained(d), sustained(pair)])


@torch.no_grad()
def run(folder, corpus):
    torch.set_num_threads(2)
    fk = KinemaSMPLX().eval()
    sp = split(corpus)
    poses = np.load(folder / f"{corpus}_free.npz")
    data = []
    for i in range(len(sp.inputs)):
        a, b = scan(state(fk, sp.targets[i]), True)
        c, d = scan(state(fk, poses[str(i)]), False)
        data.append(dict(idx=i, high_g=a, high_p=c, finger_g=b, finger_p=d))
    df = pd.DataFrame(data)
    df.to_csv(folder / f"{corpus}_high.csv", index=False)
    print(corpus, pd.crosstab(df.high_g < 15, df.high_p < 15))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
