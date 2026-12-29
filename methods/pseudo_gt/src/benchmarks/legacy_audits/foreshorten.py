"""Check 2c: does the right bone length of each signer give the depth of the arms from the front view alone? depth^2 = length^2 - apparent length^2.

The place across and up is taken from the reference (the front camera sees it), only the depth is computed; the direction is assumed: elbow in front of the
shoulder or behind it by the better constant choice per clip (generous), wrist always in front of the elbow. usage: foreshorten.py"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from against_two_cameras import REF, names, reference, score, tracks  # noqa: E402


def depth(P, bones, signs):
    X = P.copy()
    X[:, :2, 2] = P[:, :2, 2].mean()  # shoulders: no depth
    for a, b, k, s in ((0, 2, 0, signs[0]), (1, 3, 0, signs[1]), (2, 4, 1, -1), (3, 5, 1, -1)):
        flat = ((P[:, b, :2] - P[:, a, :2]) ** 2).sum(-1)
        X[:, b, 2] = X[:, a, 2] + s * np.sqrt(np.maximum(bones[k] ** 2 - flat, 0))
    X[:, 6, 2] = X[:, :2, 2].mean(1) - 0.09
    return X


if __name__ == "__main__":
    films = pickle.load(open(REF / "films.pkl", "rb"))
    B = {k: [np.nanmean([f["bones"][(5, 7)][0], f["bones"][(6, 8)][0]]), np.nanmean([f["bones"][(7, 9)][0], f["bones"][(8, 10)][0]])] for k, f in films.items()}
    mean, rng = np.nanmean(list(B.values()), 0), np.random.default_rng(0)
    print("bone lengths, mean", mean.round(3), "sd between videos", np.nanstd(list(B.values()), 0).round(4))
    rows = {}
    for c in names():
        f, P, ok = reference(c["name"])
        for k, b in (("each signer's own bones (from the two cameras)", B[c["signer"]]), ("one body for everybody (mean bones)", mean), ("one body, 5 % too long", mean * 1.05)):
            tries = [tracks(c["name"], depth(P, b, s), f) for s in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
            err = [sum(((u - v)[:, 2] ** 2).sum() for _, u, v in t) for t in tries]
            rows.setdefault(k, []).extend(tries[int(np.argmin(err))])
    for k, v in rows.items():
        score(v, k)
