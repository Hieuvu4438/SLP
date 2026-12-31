"""Is the posture of the output off in the same direction in every clip? (CPU, validation; the correction uses only training clips and outputs, no real validation clip)

Mean rotation of 41 joints per clip as a vector around the training mean (performer.py). bias = mean over the output clips minus mean over the TRAINING clips.
Every clip is turned by minus that one vector, all joints or a group of them; its movement stays.
Printed: size of the bias and its share of the squared error of the mean posture; then DTW-JPE. Clips are split in two halves of sentences: the bias of one
half corrects the other, so that nothing is fitted to the clip that is scored.
usage: bias.py <corpus> [output]"""
import sys

import kit
import numpy as np
from consensus import parts, poses, project, whole
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points
from scipy.spatial.transform import Rotation

c, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "own_residual"
va, tr = kit.split(c), kit.split(c, "train")


def mean_of(x):
    R, _ = parts(x)
    return project(R.as_matrix().reshape(-1, 41, 3, 3).mean(0)).as_matrix()


jobs = lambda X: np.stack(sum(Parallel(10)(delayed(lambda q: [mean_of(x) for x in q])(X[k:k + 100]) for k in range(0, len(X), 100)), []))  # noqa: E731
P = poses(c, name, va)
Mt, Mp, Mv = jobs([np.asarray(x) for x in tr.targets]), jobs(P), jobs([np.asarray(x) for x in va.targets])
centre = project(Mt.mean(0)).as_matrix()
log = lambda A: Rotation.from_matrix((A @ centre.transpose(0, 2, 1)).reshape(-1, 3, 3)).as_rotvec().reshape(-1, 41, 3)  # noqa: E731
vt, vp, vv = log(Mt), log(Mp), log(Mv)
mu = vt.mean(0)
G = dict(neck_head=[0, 3, 40], clavicles=[1, 2], shoulders=[4, 5], elbows=[6, 7], wrists=[8, 9], fingers=list(range(10, 40)))
print(c, name, "degrees; joints of the groups are those of the stored poses: neck, clavicles, head, shoulders, elbows, wrists, fingers, jaw")
for g, j in G.items():
    b, e, q = vp[:, j].mean(0) - mu[j], vp[:, j] - vv[:, j], vv[:, j].mean(0) - mu[j]
    print(f"  {g:10s} bias of the output {np.degrees(np.linalg.norm(b, axis=-1)).mean():5.1f}; of the real validation clips {np.degrees(np.linalg.norm(q, axis=-1)).mean():5.1f}; error of the mean posture {np.degrees(np.sqrt((e ** 2).sum(-1).mean(0))).mean():5.1f}; "
          f"share of the bias in the squared error {100 * (e.mean(0) ** 2).sum() / (e ** 2).mean(0).sum():.0f} %")


def turned(x, turn):
    R, e = parts(x)
    return whole(Rotation.from_matrix((turn[None] @ R.as_matrix().reshape(-1, 41, 3, 3)).reshape(-1, 3, 3)), e)


o, b, h, ids = load(c, "GT")
real = np.array([np.linalg.norm(b[o[k]:o[k + 1], 5:7].std(0), axis=-1) for k in range(len(ids))]).clip(1e-3)
r, base = np.arange(len(ids)), None
text = [q["text"] for q in va.inputs]
side = {t: k % 2 for k, t in enumerate(sorted(set(text)))}
half = np.array([side[t] for t in text])
rows = {"as it is": []} | {"all joints": list(range(41)), "arms, not wrists": [1, 2, 4, 5, 6, 7], "wrists": [8, 9], "fingers": list(range(10, 40)), "neck and head": [0, 3]}
for t, j in rows.items():
    new = np.repeat(np.eye(3)[None, None], len(P), 0).repeat(41, 1)
    for u in (0, 1):
        v = vp[half != u].mean(0) - mu
        for q in j:  # turn the mean of the outputs onto the mean of the training clips
            new[half == u, q] = (Rotation.from_rotvec(mu[q]) * Rotation.from_rotvec(mu[q] + v[q]).inv()).as_matrix()
    X = Parallel(10)(delayed(turned)(P[i], new[i]) for i in range(len(P)))
    J = sum(Parallel(10)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    p = np.cumsum([0] + [len(q[0]) for q in J])
    x, y = np.concatenate([q[0] for q in J]), np.concatenate([q[1] for q in J])
    q = body_hands(pairs(x.astype(np.float32), y.astype(np.float32), p, b, h, o, r, r))
    base = q if base is None else base
    e = q - base
    w = 1.96 * e.std(0) / len(e) ** .5
    a = np.mean([(np.linalg.norm(x[p[k]:p[k + 1], 5:7].std(0), axis=-1) / real[k]).clip(0, 4).mean() for k in r])
    print(f"  bias away: {t:18s} Body {q[:, 0].mean():.3f} Hands {q[:, 1].mean():.3f}  ({e[:, 0].mean():+.3f}+-{w[0]:.3f} {e[:, 1].mean():+.3f}+-{w[1]:.3f})  amplitude {a:.3f}", flush=True)
