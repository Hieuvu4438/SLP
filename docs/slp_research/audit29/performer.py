"""Does the network make up who signs? (CPU, train -> validation, nothing is trained; rotations are turned, bones keep their length)

Mean posture of a clip = mean rotation of 41 joints, as a vector v (logarithm around the mean of all training clips). The means of the training signers span a
space of at most 9 dimensions: there two clips differ because other people sign. A sentence does not say who signs, so what an output does in that space is a guess.
Printed: share of the variance of v that lies there, and how much of the variance of the real clips the output explains there and elsewhere.
Then the clip is turned to another mean posture, its movement stays: without the signer part (all, half), without the largest other part of the same size (control),
constant, and with the true signer part or the true rest (diagnosis: what there is to win).
usage: performer.py <corpus> [npz of an output, default Residual]"""
import sys
from pathlib import Path

import kit
import numpy as np
import yaml
from consensus import parts, poses, project, whole
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points
from scipy.spatial.transform import Rotation

from methods.sign_residual_refine.plans import signers

c, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "own_residual"
CFG = dict(phoenix="phoenix_smplx", csl="csl_smplx", how2sign="how2sign_smplx_soke")
va, tr = kit.split(c), kit.split(c, "train")


def mean_of(x):
    R, _ = parts(x)
    return project(R.as_matrix().reshape(-1, 41, 3, 3).mean(0)).as_matrix()


def jobs(X, at=None):
    """clips are read where they are needed, so that the training set never lies in memory"""
    at = list(range(len(X))) if at is None else at
    return np.stack(sum(Parallel(6)(delayed(lambda q: [mean_of(np.asarray(X[i])) for i in q])(at[k:k + 50]) for k in range(0, len(at), 50)), []))


some = sorted(np.random.default_rng(0).permutation(len(tr.inputs))[:8000].tolist())
Mt = jobs(tr.targets, some)
who = np.array(signers(c, [tr.inputs[i]["name"] for i in some], yaml.safe_load(Path(f"configs/data/{CFG[c]}.yaml").read_text())["data"]["root"]))
P = poses(c, name, va)
Mp, Mv = jobs(P), jobs(va.targets)
centre = project(Mt.mean(0)).as_matrix()
log = lambda A: Rotation.from_matrix((A @ centre.transpose(0, 2, 1)).reshape(-1, 3, 3)).as_rotvec().reshape(-1, 123)  # noqa: E731
vt, vp, vv = log(Mt), log(Mp), log(Mv)
mu = vt.mean(0)
people, n = np.unique(who, return_counts=True)
D = np.stack([(vt[who == p].mean(0) - mu) * (k / len(who)) ** 0.5 for p, k in zip(people, n)])
_, s, V = np.linalg.svd(D, full_matrices=False)
U = V[s > 1e-6 * s[0]]
Q = U.T @ U
inside = vt - mu - (vt - mu) @ Q
_, _, W = np.linalg.svd(inside[np.random.default_rng(0).permutation(len(inside))[:6000]], full_matrices=False)
C = W[: len(U)].T @ W[: len(U)]
print(f"{c} {name}: {len(people)} signers, space of {len(U)}; they explain {100 * (D ** 2).sum() / ((vt - mu) ** 2).sum(1).mean():.0f} % of the variance of the mean posture in training")
for t, E in (("signer space", Q), ("the rest", np.eye(123) - Q), ("control space", C)):
    a, b = (vp - mu) @ E, (vv - mu) @ E
    print(f"  {t:14s} variance of the output / of the real clips {((a - a.mean(0)) ** 2).sum() / ((b - b.mean(0)) ** 2).sum():.2f}; share of the real variance there {((b - b.mean(0)) ** 2).sum() / ((vv - vv.mean(0)) ** 2).sum():.2f}; "
          f"explained by the output {100 * (1 - ((a - b) ** 2).sum() / ((b - b.mean(0)) ** 2).sum()):.0f} %, by the training mean {100 * (1 - (b ** 2).sum() / ((b - b.mean(0)) ** 2).sum()):.0f} %; correlation {np.corrcoef((a - a.mean(0)).ravel(), (b - b.mean(0)).ravel())[0, 1]:.2f}")


def turned(x, old, new):
    R, e = parts(x)
    T = Rotation.from_matrix(new.reshape(-1, 3, 3)) * Rotation.from_matrix(old.reshape(-1, 3, 3)).inv()
    return whole(Rotation.from_matrix((T.as_matrix()[None] @ R.as_matrix().reshape(-1, 41, 3, 3)).reshape(-1, 3, 3)), e)


o, b, h, ids = load(c, "GT")
real = np.array([np.linalg.norm(b[o[k]:o[k + 1], 5:7].std(0), axis=-1) for k in range(len(ids))]).clip(1e-3)
r, base = np.arange(len(ids)), None
d = vp - mu
rows = {"as it is": vp, "signer part away": vp - d @ Q, "half of it away": vp - d @ Q / 2, "control part away": vp - d @ C, "constant posture": np.repeat(mu[None], len(vp), 0),
        "true signer part": vp - (vp - vv) @ Q, "true rest": vv + (vp - vv) @ Q, "true posture": vv}
for t, v in rows.items():
    new = np.einsum("nkab,kbc->nkac", Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(-1, 41, 3, 3), centre)
    X = Parallel(6)(delayed(turned)(P[i], Mp[i], new[i]) for i in range(len(P)))
    J = sum(Parallel(6)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    p = np.cumsum([0] + [len(q[0]) for q in J])
    x, y = np.concatenate([q[0] for q in J]), np.concatenate([q[1] for q in J])
    q = body_hands(pairs(x.astype(np.float32), y.astype(np.float32), p, b, h, o, r, r))
    base = q if base is None else base
    e = q - base
    w = 1.96 * e.std(0) / len(e) ** .5
    a = np.mean([(np.linalg.norm(x[p[k]:p[k + 1], 5:7].std(0), axis=-1) / real[k]).clip(0, 4).mean() for k in r])
    print(f"  {t:20s} Body {q[:, 0].mean():.3f} Hands {q[:, 1].mean():.3f}  ({e[:, 0].mean():+.3f}+-{w[0]:.3f} {e[:, 1].mean():+.3f}+-{w[1]:.3f})  amplitude {a:.3f}", flush=True)
