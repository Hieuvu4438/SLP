"""Picture for the side-view test: the released fit drawn on the front and on the side image of the same moment.
usage: draw_side.py <output.jpg> [clips] """

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT, corpus, frames  # noqa: E402
from side_view import Q, joints, judge  # noqa: E402
from sync import delay  # noqa: E402

from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]


def draw(im, p, colour, least=None, c=None):
    for a, b in BONES:
        cv2.line(im, *(tuple(int(v) for v in p[i]) for i in (a, b)), colour, 4)
    for i in range(7):
        cv2.circle(im, tuple(int(v) for v in p[i]), 7, colour, -1)


if __name__ == "__main__":
    torch.set_num_threads(8)
    fk, rows, want = SMPLXJoints("cpu", load_stats=False), [], int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rng = np.random.default_rng(3)
    C = corpus("how2sign", "val")
    for i in rng.permutation(len(C)):
        c = C[i]
        f, g = (OUT / f"observations/{v}/val/points/{c['name']}.npz" for v in ("how2sign", "how2sign_side"))
        if not (f.exists() and g.exists() and c["fit"].exists()):
            continue
        e, k = np.load(f), np.load(g)
        d = delay(e, k)
        if d is None or d[0] < 0.95 or d[0] - d[2] < 0.15:
            continue
        X = joints(fk, pickle.load(open(c["fit"], "rb")))
        t = np.arange(len(X))
        t = t[(t + d[1] >= 0) & (t + d[1] < len(k["points"]))]
        p, q = k["points"][:, Q].astype(float), k["conf"][:, Q].astype(float)
        P, C2 = e["points"][:, Q].astype(float), e["conf"][:, Q].astype(float)
        v, y, _, _ = judge(X[t], p[t + d[1]], q[t + d[1]], 3.0)
        w, z, _, _ = judge(X[t], P[t], C2[t], 3.0)
        F, S = frames(c["video"]), frames(OUT / f"h2s_side/clips/{c['name'].replace('rgb_front', 'rgb_side')}.mp4")
        # wrist depth in the side image: moments spread over the clip
        for u in np.linspace(0.2, 0.8, 2):
            j = int(u * (len(t) - 1))
            a, b = F[t[j]].copy(), S[t[j] + d[1]].copy()
            draw(a, z[j] * w[3] + w[4:6], (0, 0, 255))
            draw(a, P[t[j]], (0, 220, 0))
            draw(b, y[j] * v[3] + v[4:6], (0, 0, 255))
            draw(b, p[t[j] + d[1]], (0, 220, 0))
            rows.append(np.hstack([a[:, 280:1000], b[:, 200:1100]]))
        want -= 1
        if not want:
            break
    im = np.vstack(rows)
    cv2.imwrite(sys.argv[1], cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
