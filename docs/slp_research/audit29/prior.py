"""Whom does the average posture belong to? (CPU, validation; the correction is computed from training clips only)

A few people sign most training clips. A network that is not told who signs stands like them. If the people of new clips are not known, every one is as
likely as the others: turn all clips by (mean posture with every signer counted once - mean posture of the training clips). Movement stays.
usage: prior.py <corpus> [output]"""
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


who = np.array(signers(c, [q["name"] for q in tr.inputs], yaml.safe_load(Path(f"configs/data/{CFG[c]}.yaml").read_text())["data"]["root"]))
people, n = np.unique(who, return_counts=True)
draw = np.random.default_rng(0)
some = {p: draw.choice(np.where(who == p)[0], min(k, 400), replace=False).tolist() for p, k in zip(people, n)}  # clips are read one by one
of = {p: np.mean(sum(Parallel(10)(delayed(lambda q: [mean_of(np.asarray(tr.targets[i])) for i in q])(v[k:k + 40]) for k in range(0, len(v), 40)), []), 0) for p, v in some.items()}
share = project(np.average([of[p] for p in people], axis=0, weights=n))
P = poses(c, name, va)
o, b, h, ids = load(c, "GT")
r, base = np.arange(len(ids)), None
print(c, name, {str(p): int(k) for p, k in zip(people, n)})
even = project(np.mean([of[p] for p in people], 0))
root = project(np.average([of[p] for p in people], axis=0, weights=np.sqrt(n)))
arms = np.zeros(41, bool)
arms[:8] = True


def turned(x, T):
    R, e = parts(x)
    return whole(Rotation.from_matrix((T[None] @ R.as_matrix().reshape(-1, 41, 3, 3)).reshape(-1, 3, 3)), e)


half = Rotation.from_rotvec((even * share.inv()).as_rotvec() / 2)
rows = {"as it is": np.eye(3)[None].repeat(41, 0), "every signer counts once": (even * share.inv()).as_matrix(), "half way there": half.as_matrix(), "weights of the square root": (root * share.inv()).as_matrix()}
rows["once, trunk and arms only"] = np.where(arms[:, None, None], rows["every signer counts once"], np.eye(3)[None])
rows["away from it (control)"] = np.swapaxes(half.as_matrix(), 1, 2)
for t, T in rows.items():
    X = Parallel(10)(delayed(turned)(x, T) for x in P)
    J = sum(Parallel(10)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    p = np.cumsum([0] + [len(q[0]) for q in J])
    q = body_hands(pairs(np.concatenate([q[0] for q in J]).astype(np.float32), np.concatenate([q[1] for q in J]).astype(np.float32), p, b, h, o, r, r))
    base = q if base is None else base
    e = q - base
    w = 1.96 * e.std(0) / len(e) ** .5
    turn = np.degrees(np.linalg.norm(Rotation.from_matrix(T).as_rotvec(), axis=-1))
    print(f"  {t:28s} Body {q[:, 0].mean():.3f} Hands {q[:, 1].mean():.3f}  ({e[:, 0].mean():+.3f}+-{w[0]:.3f} {e[:, 1].mean():+.3f}+-{w[1]:.3f})  turned by: arms {turn[4:8].mean():.1f} wrists {turn[8:10].mean():.1f} fingers {turn[10:40].mean():.1f} degrees", flush=True)
