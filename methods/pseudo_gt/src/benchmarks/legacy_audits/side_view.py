"""Is the depth of the 3D pseudo-ground truth real? Judged by the second camera of How2Sign, which these poses never saw. (CPU, validation)

The side camera stands at about 90 degrees: its horizontal axis is the depth axis of the front view, its vertical axis is seen by both cameras and
serves as the control. For every clip ONE camera (rotation, scale, shift) are fitted to the shoulders, elbows, wrists and head of the
whole clip (the delay between the cameras comes from sync.py, from 2D points only), so the test is generous to the pose: any constant error of place, tilt or size is forgiven. What is left is movement.
usage: side_view.py [minimum confidence] ; after observe_points.py how2sign_side val
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT, corpus  # noqa: E402
from place_in_image import body  # noqa: E402
from sync import delay  # noqa: E402
from two_fitters import M, as133  # noqa: E402

from two_fitters import lag as clip_shift  # noqa: E402

from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

# COCO index of the detector, SMPL-X output joint: shoulders, elbows, wrists, nose, eyes, ears
PAIR = [(5, 16), (6, 17), (7, 18), (8, 19), (9, 20), (10, 21), (0, 55), (1, 57), (2, 56), (3, 59), (4, 58)]
Q, B = [a for a, _ in PAIR], [b for _, b in PAIR]


def camera(X, p, w, start, steps=60):
    """weak perspective: p ~ s (R X)[:2] + t, one for the clip; robust"""
    def res(v):
        y = Rotation.from_rotvec(v[:3]).apply(X.reshape(-1, 3)).reshape(X.shape)[..., :2] * v[3] + v[4:6]
        return ((y - p) * w[..., None]).ravel() / 10

    s = least_squares(res, start, loss="soft_l1", x_scale=[0.3, 0.3, 0.3, 100, 100, 100], max_nfev=steps)
    return s.x, s.cost


def start_side(X, p, w):
    """the side camera sees the signer's left or right side: try both, upright"""
    best = None
    for yaw in (-np.pi / 2, np.pi / 2):
        for flip in (0.0, np.pi):  # SMPL-X y may point up or down in these fits
            r = (Rotation.from_rotvec([0, 0, flip]) * Rotation.from_rotvec([0, yaw, 0]) * Rotation.from_rotvec([np.pi, 0, 0])).as_rotvec()
            y = Rotation.from_rotvec(r).apply(X.reshape(-1, 3)).reshape(X.shape)[..., :2]
            my, mp = np.average(y.reshape(-1, 2), 0, w.ravel()), np.average(p.reshape(-1, 2), 0, w.ravel())
            s = np.sqrt(np.average(((p - mp) ** 2).sum(-1), weights=w) / np.average(((y - my) ** 2).sum(-1), weights=w))
            v = camera(X, p, w, np.r_[r, s, mp - s * my])
            if best is None or v[1] < best[1]:
                best = v
    return best


def judge(X, p, c, least):
    """X [T,11,3] metres; p [T,11,2] pixels of the same moments -> camera, detector and pose in metres of the side image, which points count"""
    w = np.clip(c / least, 0, 1) + 1e-6
    k = slice(None, None, max(1, len(X) // 40))
    v, _ = start_side(X[k], p[k], w[k])
    v, _ = camera(X, p, w, v)
    y = Rotation.from_rotvec(v[:3]).apply(X.reshape(-1, 3)).reshape(len(X), -1, 3)[..., :2]
    return v, y, (p - v[4:6]) / v[3], c > least


def joints(fk, d):
    b = body(fk, d)[0]
    return b[:, B]


def joints133(fk, z):
    d = {"smplx_shape": np.repeat(np.asarray(z["betas"]).reshape(1, -1)[:, :10], len(z["poses"]), 0)}
    x = as133(z)
    q = z["poses"].reshape(len(z["poses"]), -1)
    d |= dict(smplx_root_pose=q[:, :3], smplx_body_pose=q[:, 3:66], smplx_lhand_pose=x[:, 30:75], smplx_rhand_pose=x[:, 75:120], smplx_jaw_pose=x[:, 120:123], smplx_expr=x[:, 123:133])
    return joints(fk, d)


def replay(fk, d):
    """the 133 numbers a generator is trained on and scored with: no root, no spine, one shape for everybody"""
    import two_fitters

    j = fk(two_fitters.feats133(d), normalised=False)[0].numpy()
    return j[:, B]


def report(name, rows):
    """rows: (clip, joint group, truth track, pose track) per clip"""
    print(name, len({r[0] for r in rows}), "clips")
    for part in ("wrist", "wrist from shoulders", "elbow from shoulders", "nose from shoulders"):
        if not any(r[1] == part and len(r[2]) > 15 for r in rows):
            continue
        t = [r[2] - r[2].mean(0) for r in rows if r[1] == part and len(r[2]) > 15]
        x = [r[3] - r[3].mean(0) for r in rows if r[1] == part and len(r[2]) > 15]
        T, P = np.concatenate(t), np.concatenate(x)
        for a, n in ((0, "depth of the front view"), (1, "height (control)")):
            if P[:, a].std() < 1e-6:
                continue
            r = [np.corrcoef(u[:, a], v[:, a])[0, 1] for u, v in zip(t, x) if u[:, a].std() > 0.005]
            gain = (T[:, a] * P[:, a]).sum() / (P[:, a] ** 2).sum()
            print(f"  {part:21s} {n:24s} movement seen {100 * T[:, a].std():5.2f} cm, in the pose {100 * P[:, a].std():5.2f}; error {100 * (T - P)[:, a].std():5.2f}; variance explained {1 - (T - P)[:, a].var() / T[:, a].var():5.2f}; correlation within a clip, median {np.median(r):.2f} (lowest quarter {np.percentile(r, 25):.2f}); best scale {gain:.2f}")


def main(least=3.0):
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    got = {"released fits (front view only)": [], "the same as 133 numbers (what models learn)": [], "How2Sign-MV3D (used the side view)": [], "front camera, detector (height only)": []}
    n = 0
    for c in corpus("how2sign", "val"):
        f, g = (OUT / f"observations/{v}/val/points/{c['name']}.npz" for v in ("how2sign", "how2sign_side"))
        if not (f.exists() and g.exists() and c["fit"].exists()):
            continue
        k, e = np.load(g), np.load(f)
        d = delay(e, k)
        if d is None or d[0] < 0.9 or d[0] - d[2] < 0.15:  # only clips whose delay is beyond doubt
            continue
        p, q = k["points"][:, Q].astype(float), k["conf"][:, Q].astype(float)
        A = joints(fk, pickle.load(open(c["fit"], "rb")))
        t = np.arange(len(A))
        t = t[(t + d[1] >= 0) & (t + d[1] < len(p))]
        tracks = {"released fits (front view only)": (A[t], t + d[1]), "the same as 133 numbers (what models learn)": (replay(fk, pickle.load(open(c["fit"], "rb")))[t], t + d[1])}
        m = M / (c["name"].replace("-rgb_front", "") + ".npz")
        if m.exists():
            z = np.load(m)
            src = z["source_frame_index"].astype(int)
            ok = (src >= 0) & ~z["synthetic_bridge_mask"].astype(bool) & ~z["source_padding_mask"].astype(bool)
            X = joints133(fk, z)
            rel = lambda v: (v[:, 4:6] - v[:, :2].mean(1, keepdims=True)).reshape(len(v), -1)  # noqa: E731
            if ok.sum() > 24:  # this release cuts the clips elsewhere: find its place by the wrists of the released fit
                r, sh = clip_shift(rel(A), rel(X), src, ok)
                i = src + sh + d[1]
                ok &= (i >= 0) & (i < len(p))
                if r > 0.9 and ok.sum() > 36:
                    tracks["How2Sign-MV3D (used the side view)"] = (X[ok], i[ok])
        n += 1
        for which, (X, i) in tracks.items():
            if len(X) < 36:
                continue
            v, y, u, good = judge(X, p[i], q[i], least)
            both = good[:, :2].all(1)
            for name, idx in (("wrist from shoulders", (4, 5)), ("elbow from shoulders", (2, 3)), ("nose from shoulders", (6,))):
                for j in idx:
                    o = good[:, j] & both
                    got[which].append((c["name"], name, (u[:, j] - u[:, :2].mean(1))[o], (y[:, j] - y[:, :2].mean(1))[o]))
            for name, idx in (("wrist", (4, 5)), ("elbow", (2, 3)), ("head", (6,))):
                for j in idx:
                    o = good[:, j]
                    got[which].append((c["name"], name, u[o, j], y[o, j]))
                    if which.startswith("released") and len(e["points"]) > t[-1]:  # how well two cameras agree on height without any 3D pose
                        h = e["points"][t][:, Q[j], 1].astype(float)
                        s = np.abs(e["points"][:, 5:7, 1].mean(1) - e["points"][:, 0, 1])
                        z = np.abs(p[:, :2, 1].mean(1) - p[:, 6, 1])
                        h = h / np.median(s) * np.median(z) / v[3]
                        got["front camera, detector (height only)"].append((c["name"], name, u[o, j], np.stack([np.zeros(o.sum()), h[o]], 1)))
    print(n, "clips with a sure delay")
    for name, r in got.items():
        report(name, r)
    pickle.dump(got, open(OUT / "side_view.pkl", "wb"))


if __name__ == "__main__":
    main(*map(float, sys.argv[1:2]))
