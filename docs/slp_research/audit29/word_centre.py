"""Hands around one word of the sentence, on validation clips: the centre of the word over its training examples, the centre of all words, one other real
example, and Residual on the frames that the official alignment joins to the window. Windows of a wrong sentence are the control for the aligner choosing
its places.  (CPU, diagnosis; rule in lab/aim/claude/brief.md)       usage: word_centre.py <corpus> <windows.json> <system> [...]"""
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
o, _, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
said = {g for t in ("own", "other") for i in at for g, _, _ in d[t][i]}
words = sorted(g for g in said if len(where[g]) >= LEAST)
take = [(g, *where[g][k]) for g in words for k in rng.permutation(len(where[g]))[:MOST]]


def hands(q):
    return [x.astype(np.float32) for _, x in points([np.asarray(tr.targets[i][a:a + W], np.float32) for _, i, a in q])]


H = np.stack(sum(Parallel(10)(delayed(hands)(take[k:k + 200]) for k in range(0, len(take), 200)), []))  # [N, 16, 2, 21, 3]
own = defaultdict(list)
for k, (g, *_) in enumerate(take):
    own[g].append(k)
centre = {g: H[k].mean(0) for g, k in own.items()}
every = np.mean(list(centre.values()), 0)
L = {n: load(c, n) for n in names}


def far(x, y):
    """mean distance along the best alignment of one hand's window, both hands"""
    return np.mean([np.mean([np.linalg.norm(x[i, s] - y[j, s], axis=-1).mean() for i, j in path(x[:, s].astype(np.float64), y[:, s].astype(np.float64))]) for s in range(2)]) * 100


def clip(i, one):
    y = h[o[at[i]]:o[at[i] + 1]]
    J = {}
    for n, (p, _, x, xi) in L.items():
        k = int(np.flatnonzero(xi == i)[0])
        z = x[p[k]:p[k + 1]]
        J[n] = z, [np.array(path(z[:, s].astype(np.float64), y[:, s].astype(np.float64))) for s in range(2)]
    rows = []
    for t, tag in enumerate(("own", "other")):
        for g, a, e in d[tag][i]:
            if g not in centre or e > len(y) or e - a != W or (tag == "other" and g in {q[0] for q in d["own"][i]}):
                continue
            w = y[a:e]
            r = [far(centre[g], w), far(every, w), far(one[g], w)]
            for z, P in J.values():
                r.append(np.mean([np.linalg.norm(z[P[s][m, 0], s] - y[P[s][m, 1], s], axis=-1).mean() for s in range(2) for m in [(P[s][:, 1] >= a) & (P[s][:, 1] < e)]]) * 100)
            rows.append((i, t, *r))
    return rows


one = {g: H[k[0]] for g, k in own.items()}
R = np.array(sum(Parallel(10)(delayed(clip)(i, one) for i in sorted(at) if all(i in L[n][3] for n in names)), []))
cols = ["centre of the word", "centre of all words", "one other example", *names]
print(f"{c} {file}: {len(words)} words, {len(H)} training examples; Hands in cm around a word")
B = {}
for t, tag in enumerate(("own sentence", "wrong sentence")):
    r = R[R[:, 1] == t]
    m = np.array([r[r[:, 0] == i, 2:].mean(0) for i in np.unique(r[:, 0])])
    B[t] = m
    print(f"  {tag}: {len(r)} windows, {len(m)} clips  " + "  ".join(f"{n} {v:.3f}" for n, v in zip(cols, m.mean(0))))
    for q in (1, *range(3, len(cols))):
        x = m[:, q] - m[:, 0]
        print(f"     {cols[q]} - centre of the word: {x.mean():+.3f}+-{1.96 * x.std() / len(x) ** .5:.3f}")
