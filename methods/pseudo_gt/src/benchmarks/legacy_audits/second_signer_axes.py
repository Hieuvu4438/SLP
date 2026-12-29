"""Which axes of a pose source carry the sentence? Two signers, the same sentence, one axis at a time. (CPU, CSL-Daily train)

1. Sentence identification from a single axis of elbows and wrists relative to the shoulders (each clip's mean removed).
2. Agreement: the two renditions are aligned in time with the two axes of the image only; then the correlation of every axis along that path.
   Real depth must agree between signers although it had no say in the alignment. Pairs of different sentences give the chance level.
usage: second_signer_axes.py <n sentences> [stride 2] [source: soke | signspark (validation only) | a folder under observations/csl/<split>] [split]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT  # noqa: E402
from second_signer import D, dtw, pack, pairs, score, table  # noqa: E402, F401

SMPLX = [16, 17, 18, 19, 20, 21, 55]


@nb.njit(cache=True)
def path(a, b):
    """DTW path between [n,d] and [m,d]"""
    n, m = len(a), len(b)
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0
    for i in range(n):
        for j in range(m):
            C[i + 1, j + 1] = np.sqrt(((a[i] - b[j]) ** 2).sum()) + min(C[i, j], C[i, j + 1], C[i + 1, j])
    i, j, I, J = n, m, [n - 1], [m - 1]
    while i > 1 or j > 1:
        u, l, g = C[i - 1, j], C[i, j - 1], C[i - 1, j - 1]
        if g <= u and g <= l:
            i, j = i - 1, j - 1
        elif u <= l:
            i -= 1
        else:
            j -= 1
        I.append(i - 1)
        J.append(j - 1)
    return np.array(I), np.array(J)


def arms(source, fk, name, split="train"):
    """[T,4,3] elbows and wrists relative to the middle of the shoulders, metres, axes across / up / depth"""
    if source == "soke":
        from place_in_image import body

        x = body(fk, pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{name}.pkl", "rb")))[0][:, SMPLX]
        return x[:, 2:6] - x[:, :2].mean(1, keepdims=True)
    if source == "signspark":
        from place_in_image import body
        from signspark import Clips, released

        arms.files = getattr(arms, "files", None) or Clips("csl_dev")
        x = body(fk, released(arms.files.get(name)))[0][:, SMPLX]
        return x[:, 2:6] - x[:, :2].mean(1, keepdims=True)
    if source == "nlf_l":
        zb = np.load(OUT / "observations/csl" / split / "body" / f"{name}.npz")
        j = zb["joints"].astype(np.float64)[:, SMPLX[:6]]
        step = int(zb["step"]) if "step" in zb else 1
        rel = j[:, 2:6] - j[:, :2].mean(1, keepdims=True)
        if step > 1:
            n_full = len(np.load(OUT / "observations/csl" / split / "points" / f"{name}.npz")["points"])
            st = np.arange(len(rel), dtype=np.float64) * step
            dt = np.clip(np.arange(n_full, dtype=np.float64), 0, st[-1])
            out = np.empty((n_full, 4, 3), np.float64)
            for q in range(4):
                for c in range(3):
                    out[:, q, c] = np.interp(dt, st, rel[:, q, c])
            return out
        return rel
    z = np.load(OUT / "observations/csl" / split / source / f"{name}.npz")["points"]
    return z[:, 7:11]  # predicted relative to the shoulders already


def main(n, stride=2, source="soke", split="train"):
    import torch

    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    P = pairs(n, split=split)
    if source == "signspark" or split == "val":  # the same clips for every source
        from signspark import Clips

        there = set(Clips("csl_dev").names())
        P = [p for p in P if p[0]["name"] in there and p[1]["name"] in there]
    if source not in ("soke", "signspark"):
        sub = "body" if source == "nlf_l" else source
        have = lambda r: (OUT / "observations/csl" / split / sub / f"{r['name']}.npz").exists()  # noqa: E731
        P = [p for p in P if have(p[0]) and have(p[1])]
    A, B = ([arms(source, fk, p[k]["name"], split)[::stride] for p in P] for k in (0, 1))
    A, B = ([x - x.mean(0) for x in V] for V in (A, B))
    print(f"{source}: {len(P)} sentences, two signers each; chance R@1 {100 / len(P):.2f} %")
    print("  movement (sd, cm) across/up/depth", (100 * np.std(np.concatenate(A), (0, 1))).round(2))
    for axes, name in (((0,), "across only"), ((1,), "up only"), ((2,), "DEPTH only"), ((0, 1), "image plane"), ((0, 1, 2), "all three")):
        k = len(axes)
        (a, a0), (b, b0) = (pack([x[..., list(axes)].reshape(len(x), -1) for x in V]) for V in (A, B))
        one = lambda s: np.ones((len(s), 4), np.float32)  # noqa: E731
        score(table(a, a0, b, b0, one(a), one(b), k, True), name)
    for title, shift in (("same sentence", 0), ("another sentence", 1)):
        r = []
        for i in range(len(A)):
            x, y = A[i], B[(i + shift) % len(B)]
            I, J = path(x[..., :2].reshape(len(x), -1).astype(np.float64), y[..., :2].reshape(len(y), -1).astype(np.float64))
            u, v = x[I], y[J]
            r.append([[np.corrcoef(u[:, q, c], v[:, q, c])[0, 1] if u[:, q, c].std() > 1e-3 and v[:, q, c].std() > 1e-3 else np.nan for c in range(3)] for q in range(4)])
        r = np.nanmedian(np.array(r), 0)
        print(f"  {title:17s} aligned by the image plane; correlation across/up/depth: left wrist {r[2].round(2)}, right wrist {r[3].round(2)}, left elbow {r[0].round(2)}, right elbow {r[1].round(2)}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2, *sys.argv[3:5])
