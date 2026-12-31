"""Does a word tell where the hands go, beyond what the system already shows? Validation clips; windows of words as in word_centre.py. Place of each wrist from
the neck, averaged over the window, guessed by cross-validated linear regression from the system, from the word's mean place in training, and from both.
(CPU, diagnosis; rule in lab/reach/BRIEF.md)       usage: word_place.py <corpus> <windows.json> <system> [...]"""
import json
import sys
from collections import defaultdict

import kit
import numpy as np
from by_path import path
from joblib import Parallel, delayed
from kin import load, points

c, file, names = sys.argv[1], sys.argv[2], sys.argv[3:]
LEAST, MOST, W = 20, 40, 16
rng = np.random.default_rng(0)
d = json.load(open(f"outputs/caf_improve/ground/{file}"))
tr = kit.split(c, "train")
number = {x["name"]: k for k, x in enumerate(tr.inputs)}
where = defaultdict(list)
for n, q in d["train"].items():
    for g, a, e in q:
        if e - a == W and e <= len(tr.targets[number[n]]):
            where[g].append((number[n], a))
o, b, _, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
said = {g for t in ("own", "other") for i in at for g, _, _ in d[t][i]}
words = sorted(g for g in said if len(where[g]) >= LEAST)
take = [(g, *where[g][k]) for g in words for k in rng.permutation(len(where[g]))[:MOST]]


def wrists(q):
    return [((x[:, 5:7] - x[:, :1]) * 100).mean(0) for x, _ in points([np.asarray(tr.targets[i][a:a + W:3], np.float32) for _, i, a in q])]


V = np.array(sum(Parallel(10)(delayed(wrists)(take[k:k + 200]) for k in range(0, len(take), 200)), [])).reshape(-1, 6)
own = defaultdict(list)
for k, (g, *_) in enumerate(take):
    own[g].append(k)
place = {g: V[k].mean(0) for g, k in own.items()}
L = {n: load(c, n) for n in names}
find = {n: {int(i): k for k, i in enumerate(q[3])} for n, q in L.items()}


def clip(i):
    y = b[o[at[i]]:o[at[i] + 1]]
    J = {}
    for n in names:
        p, x = L[n][0], L[n][1]
        z = x[p[find[n][i]]:p[find[n][i] + 1]]
        J[n] = (z[:, 5:7] - z[:, :1]) * 100, np.array(path(z.astype(np.float64), y.astype(np.float64)))
    rows = []
    for t, tag in enumerate(("own", "other")):
        for g, a, e in d[tag][i]:
            if g not in place or e > len(y) or e - a != W or (tag == "other" and g in {q[0] for q in d["own"][i]}):
                continue
            r = [((y[a:e, 5:7] - y[a:e, :1]) * 100).mean(0).ravel(), place[g]]
            r += [z[P[(P[:, 1] >= a) & (P[:, 1] < e), 0]].mean(0).ravel() for z, P in J.values()]
            rows.append(np.concatenate(([i, t], *r)))
    return rows


R = np.array(sum(Parallel(8)(delayed(clip)(i) for i in sorted(at) if all(i in find[n] for n in names)), []))
print(f"{c}: {len(words)} words, {len(V)} training examples; share of the variance of the place of the wrists that is explained on clips kept apart")


def read(r, cols):
    """R2 per coordinate [6] with 5 folds of clips"""
    X = np.c_[np.ones(len(r)), r[:, cols]]
    u = np.unique(r[:, 0])
    f = dict(zip(u, np.random.default_rng(0).permutation(len(u)) % 5))
    f = np.array([f[i] for i in r[:, 0]])
    Y, P = r[:, 2:8], np.zeros((len(r), 6))
    for k in range(5):
        P[f == k] = X[f == k] @ np.linalg.lstsq(X[f != k], Y[f != k], rcond=None)[0]
    return 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0), P


ax = int(np.abs((b[:, 11] - b[:, 0]).mean(0)).argmax())
word = list(range(8, 14))
for t, tag in enumerate(("own sentence", "wrong sentence")):
    r = R[R[:, 1] == t]
    print(f"  {tag}, {len(r)} windows")
    print(f"     {'word alone':22s} all {read(r, word)[0].mean():.3f}  height left / right {read(r, word)[0][ax]:.3f} / {read(r, word)[0][3 + ax]:.3f}")
    for k, n in enumerate(names):
        s = list(range(14 + 6 * k, 20 + 6 * k))
        (q, P), (q2, P2) = read(r, s), read(r, s + word)
        print(f"     {n:22s} all {q.mean():.3f}  height {q[ax]:.3f} / {q[3 + ax]:.3f}   with the word {q2.mean():.3f} ({(q2 - q).mean():+.3f})  height {(q2 - q)[ax]:+.3f} / {(q2 - q)[3 + ax]:+.3f}")
        if k == 0:
            y = r[:, 2 + 3 + ax] * np.sign((b[:, 11] - b[:, 0]).mean(0)[ax])
            m = y >= np.percentile(y, 75)
            sg = np.sign((b[:, 11] - b[:, 0]).mean(0)[ax])
            err = [((v * sg) - y)[m].mean() for v in (r[:, s[3 + ax]], P[:, 3 + ax], P2[:, 3 + ax])]
            print("        highest quarter, right wrist, height minus the person's (cm): system {:+.1f}, calibrated {:+.1f}, with the word {:+.1f}".format(*err))
