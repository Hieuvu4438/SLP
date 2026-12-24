"""Paired differences between rows of the comparison table, with 95 % intervals. (CPU)

Bootstrap over sentences: clips with the same text are drawn together (CSL-Daily: several signers per sentence).
usage: final_pairs.py <corpus> <row> <other row> [...]      rows = labels in outputs/slp_redesign/final_<corpus>.json
Prints  row - other row : Body, Hand (negative = row is better), signs in points (positive = row is better).
"""

import sys

import numpy as np
from kit import ROOT, split


def read(c, a):
    z = np.load(ROOT / "final" / f"{c}_{a}.npz")
    hits = [z[k].sum(1) if z[k].ndim > 1 else z[k] for k in z.files if k.startswith("hits_")]
    return {int(i): (d[1], d[2], h, n) for i, d, h, n in zip(z["ids"], z["dist"], np.mean(hits, 0) if hits else np.zeros(len(z["ids"])), z["signs"])}


def main(c, row, *others, draws=4000):
    text = [x["text"] for x in split(c).inputs]
    a, rng = read(c, row), np.random.default_rng(0)
    for name in others:
        b = read(c, name)
        ids = sorted(set(a) & set(b))
        _, group = np.unique([text[i] for i in ids], return_inverse=True)
        x = np.array([[a[i][0] - b[i][0], a[i][1] - b[i][1], a[i][2] - b[i][2], a[i][3], 1] for i in ids], float)
        g = np.zeros((group.max() + 1, 5))
        np.add.at(g, group, x)
        pick = rng.integers(0, len(g), (draws, len(g)))
        s = np.concatenate((g.sum(0)[None], np.stack([g[p].sum(0) for p in pick])))
        r = np.stack((s[:, 0] / s[:, 4], s[:, 1] / s[:, 4], 100 * s[:, 2] / np.maximum(s[:, 3], 1)), 1)
        lo, hi = np.percentile(r[1:], [2.5, 97.5], axis=0)
        print(f"{c} {row} - {name} ({len(ids)} clips): " + ", ".join(f"{k} {r[0, j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}]" for j, k in enumerate(("Body", "Hand", "signs"))), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
