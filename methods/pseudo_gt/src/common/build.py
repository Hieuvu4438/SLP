"""Observations -> one pose file per clip, in the format of the SOKE release, with what was seen and how sure it is. (CPU or a small share of one GPU)

Same frames as the released file (so lengths and splits stay comparable), same keys, two new ones:
  doubt      [T,6,3] expected error in cm of elbows, wrists, and the two hands' finger tips; axes: across, up, forward
  hand_state [T,2]   0 the hand rests or is outside the picture, 1 seen, 2 filled in between two seen moments (at most a third of a second)
Face (jaw, expression) is copied from the release: it is not a subject of this work.
usage: build.py <corpus> <split> <reader of depth> <output folder name> [hands folder]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "audit")]
from clips import OUT, corpus  # noqa: E402
from fit import Arms, fit, rotation  # noqa: E402
from sync import heights  # noqa: E402

FPS = {"csl": 30.0, "how2sign": 24.0, "how2sign_pair": 24.0, "sgnify": 30.0}
SEEN = 2.5  # mean confidence of the 21 hand points


def place(released_heights, points, conf):
    """first video frame of the released fit: the shift for which the heights of elbows and wrists agree (the release cuts the idle start and end)"""
    b, cb = heights(dict(points=points, conf=conf))
    n, best = len(released_heights), (-2, 0)
    for s in range(0, len(b) - n + 1):
        num = den = 0.0
        for j in range(4):
            ok = cb[s : s + n, j] > 2.0
            if ok.sum() < 12:
                continue
            u, v = released_heights[ok, j], b[s : s + n, j][ok]
            u, v = u - u.mean(), v - v.mean()
            num, den = num + (u * v).sum(), den + np.sqrt((u * u).sum() * (v * v).sum())
        if den > 0:
            best = max(best, (num / den, s))
    return best


def fill(rot, seen, longest):
    """rot [T,...,3] rotation vectors of one hand; gaps up to `longest` frames between two seen moments are filled along the shortest turn"""
    T, state = len(rot), seen.astype(np.int8)
    k = np.flatnonzero(seen)
    out = rot.reshape(T, -1, 3).copy()
    for a, b in zip(k[:-1], k[1:]):
        if 1 < b - a <= longest + 1:
            t = np.arange(a + 1, b)
            for j in range(out.shape[1]):
                out[t, j] = Slerp([a, b], Rotation.from_rotvec(out[[a, b], j]))(t).as_rotvec()
            state[t] = 2
    return out.reshape(rot.shape), state


def steady(rot, state, width):
    """light smoothing of rotations inside runs where the hand is known; keeps the peaks (window of `width` frames, binomial)"""
    if width < 3:
        return rot
    T, out = len(rot), rot.copy()
    w = np.array([1, 2, 1.0]) if width == 3 else np.array([1, 4, 6, 4, 1.0])
    h = len(w) // 2
    R = Rotation.from_rotvec(rot.reshape(-1, 3)).as_matrix().reshape(*rot.shape[:-1], 3, 3)
    known = state > 0
    acc = np.zeros_like(R)
    for i, v in enumerate(w):
        t = np.clip(np.arange(T) + i - h, 0, T - 1)
        good = known[t] & known
        acc += v * np.where(good.reshape(T, *[1] * (R.ndim - 1)), R[t], R)
    u, _, vt = np.linalg.svd(acc)
    d = np.linalg.det(u @ vt)
    u[..., 2] *= d[..., None]
    out[known] = Rotation.from_matrix((u @ vt).reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape)[known]
    return out


def clip(body, c, o, reader, hands, mean, fps, released=None):
    k, z, h = (np.load(o / f / f"{c['name']}.npz") for f in ("points", reader, hands))
    pts, conf = k["points"].astype(float), k["conf"].astype(float)
    lift, doubt = z["points"].astype(np.float32), z["doubt"].astype(np.float32)
    n = min(len(pts), len(lift))
    step = int(h["step"])
    H, G, spread = h["pose"].astype(float), h["palm"].astype(float), h["palm_spread"].astype(float)
    if step > 1:  # hands were read on every second frame
        at = np.arange(len(H)) * step
        q = np.clip(np.arange(n), 0, at[-1])
        up = lambda r: Slerp(at, Rotation.from_rotvec(r))(q).as_rotvec()  # noqa: E731
        H = np.stack([np.stack([up(H[:, z_, j]) for j in range(15)], 1) for z_ in (0, 1)], 1)
        G = np.stack([up(G[:, z_]) for z_ in (0, 1)], 1)
        spread = np.stack([np.interp(q, at, spread[:, z_]) for z_ in (0, 1)], 1)
    n = min(n, len(H))
    a, m, score = 0, n, 1.0
    if released is not None:
        m = len(released["smplx_root_pose"])
        if m > n:
            m = n
        elif m < n:
            from place_in_image import body as joints_of
            from slp.evaluation.smplx_fk import SMPLXJoints

            clip.fk = getattr(clip, "fk", None) or SMPLXJoints("cpu", load_stats=False)
            J = joints_of(clip.fk, released)[0]
            sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))  # image height grows downwards
            y = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            score, a = place(y, pts[:n], conf[:n])
    q = slice(a, a + m)
    pts, conf, lift, doubt, H, G, spread = (x[q] for x in (pts, conf, lift, doubt, H, G, spread))
    seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) > SEEN
    P = torch.from_numpy(lift[:, :11])
    S = torch.from_numpy(doubt[:, :11]).clone()
    gap, L, R = int(fps / 3), [], []
    state = np.zeros((m, 2), np.int8)
    for s in (0, 1):
        both, st = fill(np.concatenate([G[:, s, None], H[:, s]], 1), seen[:, s], gap)
        both = steady(both, st, 3)
        both[st == 0] = 0
        state[:, s] = st
        L.append(both[:, 0])
        R.append(both[:, 1:].reshape(m, 45))
    palm = Rotation.from_rotvec(np.stack(L, 1).reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3)
    pd = np.where(state == 1, np.radians(np.clip(spread, 3, 60)) + 0.1, np.where(state == 2, 0.5, 5.0))
    v, p, X = fit(body, P, S, torch.from_numpy(palm), torch.from_numpy(pd.astype(np.float32)), fps)
    out = {f"smplx_{n_}hand_pose": np.where(state[:, i, None] > 0, R[i] - mean[i], 0).astype(np.float32) for i, n_ in enumerate("lr")}
    whole = np.zeros((m, 21, 3), np.float32)
    whole[:, 11:21] = v.cpu().numpy()
    from slp.evaluation.smplx_fk import SOKE_SHAPE

    out |= dict(smplx_root_pose=np.zeros((m, 3), np.float32), smplx_body_pose=whole.reshape(m, 63), smplx_shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0))
    for key, w in (("smplx_jaw_pose", 3), ("smplx_expr", 10)):
        out[key] = np.asarray(released[key][:m], np.float32) if released is not None else np.zeros((m, w), np.float32)
    tips = [11 + 4, 11 + 8, 11 + 12, 11 + 16, 11 + 20]
    out["doubt"] = 100 * np.concatenate([doubt[:, 7:11], doubt[:, tips].mean(1, keepdims=True), doubt[:, [t + 21 for t in tips]].mean(1, keepdims=True)], 1).astype(np.float32)
    out["hand_state"] = state
    return out, dict(first=a, score=float(score), miss=float((p[:, 9:11] - X[:, 9:11]).norm(dim=-1).median()))


def main(name, split, reader, folder, hands="hands1"):
    from slp.evaluation.smplx_fk import SMPLXJoints

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    body, fps = Arms(dev), FPS[name]
    fk = SMPLXJoints("cpu", load_stats=False)
    mean = [np.asarray(m).reshape(45) for m in (fk.layer.left_hand_mean, fk.layer.right_hand_mean)]
    o, to = OUT / "observations" / name.replace("_pair", "") / split, OUT / "poses" / folder / name.replace("_pair", "") / split
    to.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split) if all((o / f / f"{c['name']}.npz").exists() for f in ("points", reader, hands)) and not (to / f"{c['name']}.pkl").exists()]
    print(len(todo), "clips to build", flush=True)
    t0, info = time.time(), {}
    for i, c in enumerate(todo, 1):
        rel = pickle.load(open(c["fit"], "rb")) if str(c["fit"]).endswith(".pkl") and Path(c["fit"]).exists() else None
        d, info[c["name"]] = clip(body, c, o, reader, hands, mean, fps, rel)
        pickle.dump(d, open(to / f"{c['name']}.pkl", "wb"))
        if i % 200 == 0:
            print(i, "clips", round(i / (time.time() - t0), 2), "clips/s", flush=True)
    s = np.array([[v["score"], 100 * v["miss"]] for v in info.values()]).reshape(-1, 2)
    print("done", len(todo), "| agreement of the cut with the release, 5/50 %:", np.percentile(s[:, 0], [5, 50]).round(3) if len(s) else "", "| wrist from its target, cm:", np.percentile(s[:, 1], [50, 95]).round(2) if len(s) else "")
    pickle.dump(info, open(to.parent / f"{split}_info.pkl", "wb"))


if __name__ == "__main__":
    main(*sys.argv[1:6])
