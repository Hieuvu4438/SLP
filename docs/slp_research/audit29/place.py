"""The same question as performer.py, asked about positions of joints. (CPU, train -> validation, diagnosis: bones may stretch a little)

Turning 41 joints one by one breaks what they balance along an arm, so performer.py also measures that damage. Here a clip is its 12 body joints around the pelvis;
posture = their mean over the clip (36 numbers, m), and it is changed by adding a constant to each joint. This is linear and has the unit of DTW-JPE.
The means of the training signers span a space; what the output does in it is a guess about who signs.
usage: place.py <corpus> [output]"""
import sys
from pathlib import Path

import kit
import numpy as np
import yaml
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points

from methods.sign_residual_refine.plans import signers

c, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "own_residual"
CFG = dict(phoenix="phoenix_smplx", csl="csl_smplx", how2sign="how2sign_smplx_soke")
va, tr = kit.split(c), kit.split(c, "train")
some = np.random.default_rng(0).permutation(len(tr.inputs))[:6000].tolist()


def means(at):
    return [q[0].mean(0).ravel() for q in points([np.asarray(tr.targets[i]) for i in at])]


T = np.stack(sum(Parallel(6)(delayed(means)(some[k:k + 40]) for k in range(0, len(some), 40)), []))
who = np.array(signers(c, [tr.inputs[i]["name"] for i in some], yaml.safe_load(Path(f"configs/data/{CFG[c]}.yaml").read_text())["data"]["root"]))
people, n = np.unique(who, return_counts=True)
mu = T.mean(0)
of = np.stack([T[who == p].mean(0) for p in people])
_, s, V = np.linalg.svd((of - mu) * (n / n.sum())[:, None] ** .5, full_matrices=False)
U = V[: max(1, len(people) - 1)]
o, b, h, ids = load(c, "GT")
z = np.load(f"outputs/caf_improve/pred/{c}_{name}.npz")
J = sum(Parallel(6)(delayed(points)([z[str(int(i))] for i in ids[k:k + 40]]) for k in range(0, len(ids), 40)), [])
p = np.cumsum([0] + [len(q[0]) for q in J])
x, y = np.concatenate([q[0] for q in J]).astype(np.float32), np.concatenate([q[1] for q in J]).astype(np.float32)
r = np.arange(len(ids))
mp = np.stack([x[p[k]:p[k + 1]].mean(0).ravel() for k in r])
mv = np.stack([b[o[k]:o[k + 1]].mean(0).ravel() for k in r])
print(f"{c} {name}: {len(people)} signers; they explain {100 * ((of - mu) ** 2 * (n / n.sum())[:, None]).sum() / ((T - mu) ** 2).sum(1).mean():.0f} % of the variance of the posture in training")
inside = T - of[np.searchsorted(people, who)]
_, _, W = np.linalg.svd(inside - inside.mean(0), full_matrices=False)
S, C, E = U.T @ U, W[: len(U)].T @ W[: len(U)], np.eye(36)
for t, Q in (("signer space", S), ("the rest", E - S), ("control space", C)):
    a, v = (mp - mu) @ Q, (mv - mu) @ Q
    var = ((v - v.mean(0)) ** 2).sum()
    print(f"  {t:14s} share of the real variance {var / ((mv - mv.mean(0)) ** 2).sum():.2f}; spread of the output / real {(((a - a.mean(0)) ** 2).sum() / var) ** .5:.2f}; explained by the output {100 * (1 - ((a - v) ** 2).sum() / var):.0f} %, "
          f"by the training mean {100 * (1 - (v ** 2).sum() / var):.0f} %; correlation {np.corrcoef((a - a.mean(0)).ravel(), (v - v.mean(0)).ravel())[0, 1]:.2f}; bias of the output {np.linalg.norm(a.mean(0) - v.mean(0)):.3f}")
near = lambda m: people[np.argmin((((m - mu)[:, None] - (of - mu)[None]) @ U.T) ** 2 @ np.ones(len(U)), 1)]  # noqa: E731
print("  nearest signer, output:", dict(zip(*[q.tolist() for q in np.unique(near(mp), return_counts=True)])), " real:", dict(zip(*[q.tolist() for q in np.unique(near(mv), return_counts=True)])), f" the same for {100 * (near(mp) == near(mv)).mean():.0f} %")
real = np.array([np.linalg.norm(b[o[k]:o[k + 1], 5:7].std(0), axis=-1) for k in r]).clip(1e-3)
d, base = mp - mu, None
even = of.mean(0) - mu
rows = {"as it is": mp, "signer part = training mean": mp - d @ S, "half of it": mp - d @ S / 2, "signer part, every signer once": mp - d @ S + even, "control part = training mean": mp - d @ C, "posture = training mean": np.repeat(mu[None], len(mp), 0),
        "half of that": mp - d / 2, "true signer part": mp - (mp - mv) @ S, "true rest": mv + (mp - mv) @ S, "true posture": mv}
for t, m in rows.items():
    X = x + np.repeat((m - mp).reshape(-1, 12, 3).astype(np.float32), np.diff(p), 0)
    q = body_hands(pairs(X, y, p, b, h, o, r, r))[:, 0]
    base = q if base is None else base
    e = q - base
    print(f"  {t:32s} Body {q.mean():.3f}  ({e.mean():+.3f}+-{1.96 * e.std() / len(e) ** .5:.3f})", flush=True)
