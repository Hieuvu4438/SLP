"""Hands judged by the two-camera skeleton: palm direction and finger points relative to the wrist, axis by axis. (CPU, How2Sign validation)

Only frames where both cameras see the hand well count (mostly the hand near the side camera). No alignment except the size of the hand and one rotation
for the clip, taken from the body (the same `lay` as for the arms is not used: hands are compared in the axes of the front camera).
usage: hands_two_cameras.py ; `score_hands` judges another source
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import REF, names  # noqa: E402

TIPS, PALM = [4, 8, 12, 16, 20], [0, 5, 9, 13, 17]


def reference(name):
    z = np.load(REF / f"{name}.npz")
    out = []
    for o in (91, 112):
        p, c, g = z["points"][:, o : o + 21].astype(float), z["conf"][:, o : o + 21].astype(float), z["gap"][:, o : o + 21]
        k = (c > 5) & (g < 0.012)
        palm = k[:, PALM].all(1)
        size = np.linalg.norm(p[:, 9] - p[:, 0], axis=-1)
        palm &= np.abs(size - np.median(size[palm]) if palm.any() else size) < 0.015
        out.append((p - p[:, :1], k & palm[:, None], palm))
    return z["frame"], out


def normal(p):
    """palm normal and palm axis [n,3]"""
    a, b = p[:, 5] - p[:, 0], p[:, 17] - p[:, 0]
    n = np.cross(a, b)
    d = p[:, 9] - p[:, 0]
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9), d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)


def compare(name, H, frame, valid=None):
    """H [T,2,21,3] hand points in the axes of the front camera (right, down, away) at video frames `frame`"""
    f, ref = reference(name)
    at, rows = {int(v): i for i, v in enumerate(f)}, []
    keep = np.array([i for i, v in enumerate(frame) if int(v) in at], int)
    if len(keep) < 20:
        return rows
    j = np.array([at[int(frame[i])] for i in keep])
    for z in (0, 1):
        Y, K, palm = (a[j] for a in ref[z])
        X = H[keep, z] - H[keep, z, :1]
        m = palm & (np.abs(X).sum((1, 2)) > 0) & (valid[keep, z] if valid is not None else True)
        if m.sum() < 20:
            continue
        X, Y, K = X[m], Y[m], K[m]
        X = X * np.median(np.linalg.norm(Y[:, 9], axis=-1)) / np.median(np.linalg.norm(X[:, 9], axis=-1))
        rows.append((z, X, Y, K))
    return rows


def score_hands(rows, title):
    print(title)
    for z, n in ((0, "near hand"), (1, "far hand")):
        R = [r for r in rows if r[0] == z]
        if not R:
            continue
        X, Y, K = (np.concatenate([r[i] for r in R]) for i in (1, 2, 3))
        (na, da), (nb, db) = normal(X), normal(Y)
        ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))  # noqa: E731
        t = np.array(TIPS)
        e, k = (X - Y)[:, t], K[:, t]
        line = " / ".join(f"{100 * np.sqrt((e[..., a][k] ** 2).mean()):.2f}" for a in range(3))
        cor = " / ".join(f"{np.corrcoef(X[:, t][..., a][k], Y[:, t][..., a][k])[0, 1]:.2f}" for a in range(3))
        print(f"   {n:9s} {len(X):6d} frames | palm facing off by {np.median(ang(na, nb)):5.1f} deg (over 45: {100 * (ang(na, nb) > 45).mean():4.1f} %), hand axis {np.median(ang(da, db)):5.1f} deg | finger tips from the wrist, across/up/DEPTH: error {line} cm, correlation {cor} | 3D {100 * np.linalg.norm(e, axis=-1)[k].mean():.2f} cm")


def main():
    import torch
    from clips import OUT
    from place_in_image import body
    from shape_noise import default_hand

    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    fk, rows = SMPLXJoints("cpu", load_stats=False), {}
    for c in names():
        if c["fit"].exists():
            d = pickle.load(open(c["fit"], "rb"))
            _, L, R = body(fk, d)
            H = np.stack([L, R], 1)
            up = np.sign(np.median(body(fk, d)[0][:, 55, 1] - body(fk, d)[0][:, 9, 1]))  # the released fits may use y up or y down
            H = H * ([1, 1, 1] if up < 0 else [1, -1, -1])
            seen = np.stack([~default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1] for z in "lr"], 1)
            rows.setdefault("NSA fits released for How2Sign", []).extend(compare(c["name"], H, np.arange(len(H)), seen))
        for folder, title in (("hands1", "WiLoR, one crop"), ("hands3", "WiLoR, three crops")):
            f = OUT / "observations/how2sign/val" / folder / f"{c['name']}.npz"
            if f.exists():
                z = np.load(f)
                rows.setdefault(title, []).extend(compare(c["name"], z["xyz"].astype(float), np.arange(len(z["xyz"])) * int(z["step"])))
        for f in sorted((OUT / "observations/how2sign/val").glob(f"lifter*/{c['name']}.npz")):
            p = np.load(f)["points"].astype(float)
            rows.setdefault(f.parent.name, []).extend(compare(c["name"], np.stack([p[:, 11:32], p[:, 32:53]], 1), np.arange(len(p))))
    for k, v in rows.items():
        score_hands(v, k)


if __name__ == "__main__":
    main()
