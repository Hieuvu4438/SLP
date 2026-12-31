"""What is there to win by trusting the plan clip by clip? (CPU, validation, the share of right signs from glosses, for diagnosis only)
Three behaviours exist already, at the same length: Residual (obeys the plan), the co-learned network with the plan, the same network without it.
A rule that sees how right the plan is picks one of them; the rule is fitted on one half of the clips and scored on the other.
`best` picks by the score itself: no rule can do better, and part of it is luck, which `two draws` measures with two seeds of Residual.
usage: trust_room.py <corpus> <name=file.npz> ...       the first is the control"""
import json
import sys

import numpy as np
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import load, points
from plan_errors import lcs

c, items = sys.argv[1], dict(q.split("=") for q in sys.argv[2:])
P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
O = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
o, b, h, ids = load(c, "GT")
r = np.arange(len(ids))
hit = np.array([len(lcs(P[int(i)], O[int(i)])) for i in ids])
right = 2 * hit / np.array([max(1, len(P[int(i)]) + len(O[int(i)])) for i in ids])  # extra signs count as errors too


def score(f):
    z = np.load(f)
    if "0" not in z.files:  # predictions.npz of a run is keyed by clip name
        import kit
        n = [x["name"].replace("/", "__") for x in kit.split(c).inputs]
        z = {str(i): z[k] for i, k in enumerate(n)}
    X = [z[str(int(i))] for i in ids]
    J = sum(Parallel(4)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    p = np.cumsum([0] + [len(q[0]) for q in J])
    return body_hands(pairs(np.concatenate([q[0] for q in J]).astype(np.float32), np.concatenate([q[1] for q in J]).astype(np.float32), p, b, h, o, r, r))


S = {n: score(f) for n, f in items.items()}
names = list(S)
T = np.stack([S[n] for n in names], 1)  # clips, systems, (body, hands)
np.save(f"outputs/slp_research/review29/trust_room_{c}.npy", T)
for n in names:
    print(f"{n:14s} {S[n][:, 0].mean():.3f} {S[n][:, 1].mean():.3f}")


def rule(v, use, bins, seeds=40):
    """groups of clips by v; every group takes the system with the least Body + Hands on the other half"""
    out = []
    for s in range(seeds):
        half = np.random.default_rng(s).permutation(len(v)) % 2
        got = np.zeros((len(v), 2))
        for a in (0, 1):
            e = np.quantile(v[half == a], np.linspace(0, 1, bins + 1)[1:-1])
            for k in range(bins):
                A, B = (half == a) & (np.digitize(v, e) == k), (half != a) & (np.digitize(v, e) == k)
                j = use[int(T[A][:, use].sum(-1).mean(0).argmin())]
                got[B] = T[B, j]
        out.append(got.mean(0))
    return np.mean(out, 0)


for use in ([0, 1], [1, 2], [0, 1, 2]):
    for bins in (4, 8):
        q = rule(right, use, bins)
        print(f"rule by the share of right signs, {bins} groups, {' / '.join(names[u] for u in use)}: {q[0]:.3f} {q[1]:.3f}   to {names[1]} {q[0] - T[:, 1, 0].mean():+.3f} {q[1] - T[:, 1, 1].mean():+.3f}", flush=True)
for use in ([0, 1], [1, 2], [0, 1, 2], [0, 3]):
    if max(use) < len(names):
        j = T[:, use].sum(-1).argmin(1)
        q = T[r, np.array(use)[j]].mean(0)
        print(f"best by the score itself, {' / '.join(names[u] for u in use)}: {q[0]:.3f} {q[1]:.3f}   to the best single one {q[0] - T[:, use, 0].mean(0).min():+.3f} {q[1] - T[:, use, 1].mean(0).min():+.3f}")
