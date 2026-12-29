"""The aligned mean of several outputs as a motion one can play: rotations are averaged, not joints. (CPU, validation, diagnosis only)

Every output is laid on the time line of A (alignment of outputs, no real clip); the rotations of every joint are averaged (chordal mean).
Variants: mean = the mean itself; slow = A plus only what the mean changes slower than 1 Hz; seeds of one kind are the control.
usage: consensus.py <corpus> <out tag> <A> <B> ...     sources: names of outputs/caf_improve/pred, run folders, npz of together.py, or V23/MaDiS/SignNMFlow
writes /dev/shm/review29/poses_<corpus>_<tag>_<variant>.npz  {index: normalised poses}, to be scored by r1.py (SiCLIP) and here (DTW-JPE, DTW-PA-JPE)
"""
import json
import sys
from pathlib import Path

import kit
import numpy as np
from blend import lay
from joblib import Parallel, delayed
from kin import points
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from slp.evaluation import evaluate
from slp.evaluation.smplx_fk import soke_stats

M, S = soke_stats()
OUT = Path("/dev/shm/review29")


def poses(c, n, va):
    f = Path(f"outputs/caf_improve/pred/{c}_{n}.npz")
    if n in ("V23", "MaDiS", "SignNMFlow"):
        from parts import outputs
        P = outputs(c, n, va)
        return [np.asarray(P[i], np.float32) for i in range(len(va.inputs))]
    if n.endswith(".npz") or f.exists():
        z = np.load(n if n.endswith(".npz") else f)
        return [z[str(i)] for i in range(len(va.inputs))]
    z = np.load(Path(n) / "predictions.npz")
    return [z[r["name"].replace("/", "__")] for r in va.inputs]


def parts(x):
    x = np.asarray(x, np.float64) * S + M
    return Rotation.from_rotvec(x[:, :123].reshape(-1, 3)), x[:, 123:]


def whole(R, e):
    return ((np.concatenate((R.as_rotvec().reshape(len(e), 123), e), 1) - M) / S).astype(np.float32)


def project(X):
    u, _, v = np.linalg.svd(X)
    d = np.linalg.det(u @ v)
    u[..., -1] *= d[..., None]
    return Rotation.from_matrix(u @ v)


def one(P, J):
    """P: poses of every source for one sentence, J their joints -> the mean and the slow variant"""
    R0, e0 = parts(P[0])
    T, X, E = len(e0), R0.as_matrix(), e0.copy()
    Q0 = np.concatenate((J[0][0], J[0][1][:, 0], J[0][1][:, 1]), 1).astype(np.float32)
    for p, (b, h) in zip(P[1:], J[1:]):
        lo, hi = lay(Q0, np.concatenate((b, h[:, 0], h[:, 1]), 1).astype(np.float32))
        R, e = parts(p)
        m = R.as_matrix().reshape(len(e), 41, 3, 3)
        c = np.concatenate((np.zeros((1, 41, 3, 3)), m.cumsum(0)))
        f = np.concatenate((np.zeros((1, 10)), e.cumsum(0)))
        w = (hi - lo + 1).astype(float)
        X = X + ((c[hi + 1] - c[lo]) / w[:, None, None, None]).reshape(-1, 3, 3)
        E = E + (f[hi + 1] - f[lo]) / w[:, None]
    R, e = project(X / len(P)), E / len(P)
    d = gaussian_filter1d((R * R0.inv()).as_rotvec().reshape(T, 123), 0.8326 / (2 * np.pi) * 25, axis=0, mode="nearest")
    s = gaussian_filter1d(e - e0, 0.8326 / (2 * np.pi) * 25, axis=0, mode="nearest")
    return whole(R, e), whole(Rotation.from_rotvec(d.reshape(-1, 3)) * R0, e0 + s)


if __name__ == "__main__":
    c, tag, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    va = kit.split(c)
    P = [poses(c, n, va) for n in names]
    N = len(va.inputs)
    J = [sum(Parallel(12)(delayed(points)(p[k:k + 40]) for k in range(0, N, 40)), []) for p in P]
    out = Parallel(12)(delayed(one)([p[i] for p in P], [j[i] for j in J]) for i in range(N))
    print(c, tag, names, flush=True)
    keys = ["soke_dtw_jpe_body", "soke_dtw_jpe_hand", "soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_hand"]
    G = [np.asarray(va.targets[i]) for i in range(N)]
    for v, X in (("A", P[0]), ("mean", [o[0] for o in out]), ("slow", [o[1] for o in out])):
        if v == "A" and "A" not in tag:
            continue
        np.savez(OUT / f"poses_{c}_{tag}_{v}.npz", **{str(i): x for i, x in enumerate(X)})
        cut = [range(k, N, 18) for k in range(18)]
        q = Parallel(18)(delayed(evaluate)([X[i] for i in w], [G[i] for i in w], keys) for w in cut)
        s = {k: sum(r[k] * len(w) for r, w in zip(q, cut)) / N for k in keys}  # the official scores are means over clips
        print(f"  {tag:10s} {v:5s}", " ".join(f"{s[k]:.3f}" for k in keys), f" length {sum(map(len, X)) / sum(map(len, G)):.3f}", flush=True)
