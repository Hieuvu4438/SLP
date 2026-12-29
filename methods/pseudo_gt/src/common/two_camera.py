"""A 3D skeleton of the signer from two uncalibrated, unsynchronised cameras. No body model and no 3D estimate is used.

How2Sign films every signer with a front and a side camera that do not start together. For each source video this script finds
  1. the delay, from the height of the arms, which both cameras see (all clips of the video vote);
  2. the side camera (rotation, place, both focal lengths), from two facts: rays of the same joint must meet, and a signer's bones keep their length;
  3. the 3D place of every joint in every frame, with the distance between the two rays as its error.
Units: upper arm + forearm of the signer = 0.53 m, because the true size of a person cannot be seen from two uncalibrated cameras.
usage: two_camera.py <val|train>
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "audit")]
from clips import OUT, corpus  # noqa: E402
from sync import heights  # noqa: E402

OBS = OUT / "observations"
ARM, CENTRE = 0.53, np.array([640.0, 360.0])
SIDE = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])  # a camera at the signer's left, looking at them
# COCO: nose 0, eyes 1 2, ears 3 4, shoulders 5 6, elbows 7 8, wrists 9 10; hands from 91 (left) and 112 (right)
MEET = [0, 1, 3, 5, 6, 7, 8, 9, 10, 91, 96, 100, 104, 108, 112, 117, 121, 125, 129]
BONES = [(5, 7, 0), (6, 8, 0), (7, 9, 1), (8, 10, 1), (5, 6, 2)]


def vote(clips, most=60, least=2.5):
    """delay of the side camera for one video: (correlation, g, best correlation elsewhere)"""
    out = []
    H = [(*heights(f), *heights(s)) for f, s in clips]
    for g in range(-most, most + 1):
        n = a2 = b2 = 0.0
        for a, ca, b, cb in H:
            t = np.arange(len(a))
            t = t[(t + g >= 0) & (t + g < len(b))]
            if len(t) < 24:
                continue
            for j in range(4):
                ok = (ca[t, j] > least) & (cb[t + g, j] > least)
                if ok.sum() < 20:
                    continue
                u, v = a[t, j][ok], b[t + g, j][ok]
                u, v = u - u.mean(), v - v.mean()
                n, a2, b2 = n + (u * v).sum(), a2 + (u * u).sum(), b2 + (v * v).sum()
        if a2 > 0:
            out.append((n / np.sqrt(a2 * b2 + 1e-12), g))
    if not out:
        return None
    r, g = max(out)
    return r, g, max([q for q, h in out if abs(h - g) > 8], default=-1)


def rays(v, front, side):
    """origins and unit directions of both cameras in the frame of the front camera; pixels [...,2]"""
    f1, f2 = np.exp(v[0]), np.exp(v[1])
    R = Rotation.from_rotvec(v[2:5]).as_matrix() @ SIDE
    a = np.concatenate([(front - CENTRE) / f1, np.ones((*front.shape[:-1], 1))], -1)
    b = np.concatenate([(side - CENTRE) / f2, np.ones((*side.shape[:-1], 1))], -1) @ R
    return a / np.linalg.norm(a, axis=-1, keepdims=True), v[5:8], b / np.linalg.norm(b, axis=-1, keepdims=True)


def meet(v, front, side):
    """3D point nearest to both rays, and the gap between the rays"""
    a, o, b = rays(v, front, side)
    ab, ao, bo = (a * b).sum(-1), a @ o, b @ o
    k = 1 - ab**2 + 1e-9
    s, t = (ao - ab * bo) / k, (ab * ao - bo) / k
    x, y = s[..., None] * a, o + t[..., None] * b
    return (x + y) / 2, np.linalg.norm(x - y, axis=-1), s, t


def solve(front, side, cf, cs, keep=400):
    """front, side [N,133,2] synchronous pixels, cf, cs confidences -> camera vector, bones, quality"""
    pick = np.random.default_rng(0).permutation(len(front))[:keep]
    F, S = front[pick], side[pick]
    w = np.sqrt(np.clip(np.minimum(cf, cs)[pick] / 4, 0, 1))

    def res(v, full=False):
        x, gap, s, t = meet(v, F[:, MEET], S[:, MEET])
        x_all = np.zeros((len(F), 133, 3))
        x_all[:, MEET] = x
        up, share, wide = v[8:11]
        L = [ARM * share, ARM * (1 - share), wide]
        r = [(gap * w[:, MEET] / 0.01).ravel()]
        for a, b, k in BONES:
            r.append((np.linalg.norm(x_all[:, a] - x_all[:, b], axis=-1) - L[k]) * w[:, a] * w[:, b] / 0.02)
        r = np.concatenate(r)
        r = np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r**2) - 1))  # soft L1
        prior = [(v[0] - np.log(1000)) / 0.2, (v[1] - np.log(1000)) / 0.2, *(v[2:5] / 0.3), (share - 0.53) / 0.02, (wide - 0.34) / 0.03, up]
        behind = np.minimum(np.concatenate([s.ravel(), t.ravel()]) - 0.3, 0) * 10
        return np.concatenate([r, np.array(prior) * np.sqrt(len(F)) * 0.5, behind])

    width = np.median(np.linalg.norm(F[:, 5] - F[:, 6], axis=-1))
    z = 1000 * 0.34 / width  # distance of the signer from the front camera
    mid = np.median((F[:, 5] + F[:, 6]) / 2 - CENTRE, 0) / 1000 * z
    long = np.median(np.abs(S[:, 5:7, 1].mean(1) - S[:, 0, 1])) / np.median(np.abs(F[:, 5:7, 1].mean(1) - F[:, 0, 1]))
    z2 = z / long
    m2 = np.median(S[:, 5] - CENTRE, 0) / 1000 * z2
    # the side camera sees the shoulder at m2 and distance z2: place it accordingly
    o = np.array([mid[0], mid[1], z]) - SIDE.T @ np.array([m2[0], m2[1], z2])
    v = np.r_[np.log(1000), np.log(1000), 0, 0, 0, o, 0, 0.53, 0.34]
    s = least_squares(res, v, x_scale=np.r_[0.1, 0.1, [0.05] * 3, [0.1] * 3, 1, 0.02, 0.02], max_nfev=80)
    return s.x, s.cost / len(F)


def film(job):
    name, items, split = job
    side = "how2sign_side"
    L = lambda n, v: {k: a for k, a in np.load(OBS / v / split / "points" / f"{n}.npz").items()}  # noqa: E731
    clips = [(L(n, "how2sign"), L(n, side)) for n in items]
    # Reject mislabeled front-as-side duplicate videos (e.g. 3HCjTYIijec-2 in How2Sign val)
    diffs = []
    for f_, s_ in clips[:3]:
        n_ = min(len(f_["points"]), len(s_["points"]))
        if n_ > 10:
            ok_ = (f_["conf"][:n_, 9] > 3) & (s_["conf"][:n_, 9] > 3)
            if ok_.sum() > 10:
                diffs.append(float(np.median(np.linalg.norm(f_["points"][:n_, [0, 5, 6, 9, 10]][ok_] - s_["points"][:n_, [0, 5, 6, 9, 10]][ok_], axis=-1))))
    if diffs and float(np.median(diffs)) < 15.0:
        return name, None, None, None
    d = vote(clips)
    if d is None or d[0] < 0.85 or d[0] - d[2] < 0.12:
        return name, d, None, None
    F, S, CF, CS, where = [], [], [], [], []
    for n, (f, s) in zip(items, clips):
        t = np.arange(len(f["points"]))
        t = t[(t + d[1] >= 0) & (t + d[1] < len(s["points"]))]
        F.append(f["points"][t].astype(float)); S.append(s["points"][t + d[1]].astype(float)); CF.append(f["conf"][t].astype(float)); CS.append(s["conf"][t + d[1]].astype(float))  # noqa: E702
        where.append((n, t))
    F, S, CF, CS = (np.concatenate(a) for a in (F, S, CF, CS))
    if len(F) < 60:
        return name, d, None, None
    v, cost = solve(F, S, CF, CS)
    x, gap, s, t = meet(v, F, S)
    c, out, k = np.minimum(CF, CS), {}, 0
    for n, t in where:
        q = slice(k, k + len(t))
        out[n] = dict(frame=t, points=x[q].astype(np.float32), gap=gap[q].astype(np.float32), conf=c[q].astype(np.float16))
        k += len(t)
    ok = lambda j: c[:, j] > 4  # noqa: E731
    bone = {}
    for a, b, i in BONES:
        m = ok(a) & ok(b)
        l = np.linalg.norm(x[m, a] - x[m, b], axis=-1)  # noqa: E741
        bone[(a, b)] = (np.median(l), np.percentile(l, 75) - np.percentile(l, 25)) if m.any() else (np.nan, np.nan)
    good = c[:, MEET] > 4
    return name, d, dict(camera=v, cost=cost, bones=bone, gap=float(np.median(gap[:, MEET][good])), frames=len(F)), out


def main(split):
    by = {}
    for c in corpus("how2sign", split):
        if all((OBS / v / split / "points" / f"{c['name']}.npz").exists() for v in ("how2sign", "how2sign_side")):
            by.setdefault(c["signer"], []).append(c["name"])
    to = OBS / "how2sign" / split / "two_camera"
    to.mkdir(parents=True, exist_ok=True)
    films, bad = {}, []
    with ProcessPoolExecutor(8) as pool:
        for name, d, meta, out in pool.map(film, [(k, v, split) for k, v in by.items()]):
            if meta is None:
                bad.append((name, d))
                continue
            films[name] = dict(meta, delay=d)
            for n, o in out.items():
                np.savez(to / f"{n}.npz", **o)
    pickle.dump(films, open(to / "films.pkl", "wb"))
    if not films:
        print("nothing solved", bad[:5])
        return
    V = np.array([f["camera"] for f in films.values()])
    say = lambda x: np.round(np.percentile(x, [10, 50, 90]), 3).tolist()  # noqa: E731
    print(f"{split}: {len(films)} source videos solved, {len(bad)} without a sure delay; {sum(len(by[k]) for k in films)} clips; {sum(f['frames'] for f in films.values())} frames (10/50/90 %)")
    print("delay", say([f["delay"][1] for f in films.values()]), "| gap between rays, cm", say([100 * f["gap"] for f in films.values()]))
    R = np.array([Rotation.from_rotvec(v[2:5]).as_euler("yxz", degrees=True) for v in V])
    print("focal lengths", say(np.exp(V[:, 0])), say(np.exp(V[:, 1])), "| side camera turned away from 90 degrees: yaw", say(R[:, 0]), "pitch", say(R[:, 1]), "roll", say(R[:, 2]))
    for a, b, _ in BONES:
        x = np.array([f["bones"][(a, b)] for f in films.values()])
        print("bone", (a, b), "length cm", say(100 * x[:, 0][np.isfinite(x[:, 0])]), "spread inside a video (interquartile, cm)", say(100 * x[:, 1][np.isfinite(x[:, 1])]))


if __name__ == "__main__":
    main(sys.argv[1])
