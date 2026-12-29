"""Does the plan matter in the space of motions? Step 2 (CSL validation, no training). See plan_risk_make.py.

For every sentence the motions of its drawn plans are compared with each other by the official Body and Hands cost.
  in use        the plan of Residual (beam search over five planners)
  mean draw     expected score of one drawn plan
  least risk    the drawn plan (or the plan in use) whose motion is closest to all drawn motions: uses NO reference, a rule a system could follow
  name risk     the same rule with the F1 of names instead of motion cost
  best of K     the draw closest to the real clip: ORACLE, bound on what choosing could give
usage: plan_risk.py [name]   (files /dev/shm/review29/<name>.npz/.json, default plan_risk)
"""
import json
import sys
from collections import Counter

import kit
import numpy as np
from fast import body_hands, pairs
from gpu_points import joints
from kin import load

what = sys.argv[1] if len(sys.argv) > 1 else "plan_risk"
va = kit.split("csl")
rows = json.load(open(f"/dev/shm/review29/{what}.json"))
z = np.load(f"/dev/shm/review29/{what}.npz")
off, x = z["off"], z["x"]
XB, XH = joints(x)
o, b, h, ids = load("csl", "GT")
B0, _ = joints(np.asarray(va.targets[0]))
assert np.abs(B0 - b[: o[1]]).max() < 1e-3, np.abs(B0 - b[: o[1]]).max()
clips, group = {}, {}
for i, y in enumerate(va.inputs):
    clips.setdefault(y["text"], []).append(i)
for k, (t, *_) in enumerate(rows):
    group.setdefault(t, []).append(k)


def f1(a, b):
    n = sum((Counter(a) & Counter(b)).values())
    return 2 * n / max(1, len(a) + len(b))


I, J, U, V = [], [], [], []
for t, K in group.items():
    for a in K:
        I += [a] * (a - K[0])
        J += range(K[0], a)
        U += [a] * len(clips[t])
        V += clips[t]
print(len(rows), "motions,", len(I), "+", len(U), "pairs", flush=True)
D = body_hands(pairs(XB, XH, off, XB, XH, off, np.array(I), np.array(J)))
G = body_hands(pairs(XB, XH, off, b, h, o, np.array(U), np.array(V)))
dist, true = dict(zip(zip(I, J), D)), dict(zip(zip(U, V), G))
O = json.load(open("outputs/caf_improve/plans/csl_oracle.json"))["val"]
names = ("in use", "mean draw", "least risk", "name risk", "best of K")
out, F, S, spread, rho = {k: [] for k in names}, {k: [] for k in names}, {k: [] for k in names}, [], []
speed = np.array([np.linalg.norm(np.diff(XB[a:e][:, [5, 6]], axis=0), axis=-1).mean() for a, e in zip(off, off[1:])])
for t, K in group.items():
    n, w = len(K), np.array([rows[k][2] for k in K], float)
    p = w / w.sum()
    M = np.zeros((n, n, 2))
    for a in range(n):
        for c in range(a):
            M[a, c] = M[c, a] = dist[K[a], K[c]]
    N = np.array([[f1(rows[a][1], rows[c][1]) for c in K] for a in K])
    risk, name = (M.sum(-1) * p).sum(1), (N * p).sum(1)
    pick = {"in use": 0, "least risk": int(risk.argmin()), "name risk": int(name.argmax())}
    spread.append((p[:, None, None] * p[None, :, None] * M).sum((0, 1)))
    for i in clips[t]:
        g = np.array([true[k, i] for k in K])
        f = np.array([f1(rows[k][1], O[i]) for k in K])
        for k, v in {**pick, "best of K": int(g.sum(1).argmin())}.items():
            out[k].append(g[v])
            F[k].append(f[v])
            S[k].append(speed[K[v]])
        out["mean draw"].append((g * p[:, None]).sum(0))
        F["mean draw"].append((f * p).sum())
        S["mean draw"].append((speed[K] * p).sum())
        if n > 5:
            rho.append((np.corrcoef(risk, g.sum(1))[0, 1], np.corrcoef(f, g.sum(1))[0, 1]))
base = np.array(out["in use"])
s = np.mean(spread, 0)
print(f"{len(base)} clips, {len(rows) / len(group):.1f} motions a sentence; two drawn motions of one sentence differ by {s[0]:.2f} / {s[1]:.2f} (Body / Hands)")
for k, v in out.items():
    v = np.array(v)
    d = v - base
    e = 1.96 * d.std(0) / np.sqrt(len(d))
    print(f"   {k:12s} Body {v[:, 0].mean():.3f} ({d[:, 0].mean():+.3f}+-{e[0]:.3f})  Hands {v[:, 1].mean():.3f} ({d[:, 1].mean():+.3f}+-{e[1]:.3f})  F1 of names {100 * np.mean(F[k]):.1f}  wrist speed {np.mean(S[k]) / np.mean(S['in use']):.3f}")
r = np.nanmean(rho, 0)
print(f"   inside a sentence, correlation with the true cost: motion risk {r[0]:+.3f}, F1 of names with the true plan {r[1]:+.3f}")
