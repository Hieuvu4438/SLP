"""Choose the plan from which a listener recovers the sentence best: how much room is there, and does it work? (CPU)

Candidates: the 64 plans drawn per sentence by plan_decode.py (training sentences: the planner that has not seen them;
validation: five planners together, plus their beam plan). Training sentences are scored against the names read off the motion,
no gloss; validation sentences against the glosses (names mapped as in plan_errors.py, diagnosis only).
    oracle     best F1 among the candidates = the most that any rule of choice can reach
    agreement  smallest expected error, known from plan_decode.py
    listener   log p(sentence | plan) - log p(sentence), IBM model 1 learned on the sentences of the other folds
    mixed      weighted sums of agreement, share of the draws, listener and length; weights from one half of the sentences,
               judged on the other half, both ways
Stop rule: a mix with the listener has to beat the same mix without it by 1 point of F1 on the training sentences.
usage: listener.py <run> <drawn_train.json> <risk.json>
"""

import collections
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from kit import pack, split
from plan_check import distance
from plan_decode import agree

from methods.plan_render_refine.names import RARE


def units(t):
    t = "".join(z for z in t if z.isalnum())
    return [*t, *(t[i : i + 2] for i in range(len(t) - 1))]


def ibm(pairs, rounds=6):
    """{name: {unit: p(unit | name)}}, {unit: p(unit)}; every plan also holds an empty name"""
    n = Counter(u for t, _ in pairs for u in units(t))
    T = None
    for _ in range(rounds):
        c = defaultdict(lambda: defaultdict(float))
        for t, p in pairs:
            q = [""] + p
            for u in units(t):
                z = [T[g].get(u, 0.0) if T else 1.0 for g in q]
                s = sum(z) or 1.0
                for g, v in zip(q, z):
                    c[g][u] += v / s
        T = {g: {u: v / sum(d.values()) for u, v in d.items()} for g, d in c.items()}
    s = sum(n.values())
    return T, {u: v / s for u, v in n.items()}


def sentence(t, cands, count, T, base, true, word):
    """features [candidates, 4], (hit, said, true) and (edit error, length) per candidate"""
    ix = {g: k for k, g in enumerate({g for p in cands for g in p})}
    drawn = [tuple(ix[g] for g in p) for p, n in zip(cands, count) for _ in range(n)]
    hear = []
    for p in cands:
        z = [T.get(g, {}) for g in ("", *p)]
        hear.append(np.mean([np.log(0.9 * sum(d.get(u, 0) for d in z) / len(z) + 0.1 * base.get(u, 1e-6)) - np.log(base.get(u, 1e-6)) for u in units(t)] or [0]))
    f = np.stack([agree([tuple(ix[g] for g in p) for p in cands], drawn).mean(1), np.log(np.array(count) + 0.5), hear, [len(p) for p in cands]], 1)
    P = [[word.get(g, g) for g in p] for p in cands]
    return f, [(len(set(p) & set(true)), len(set(p)), len(set(true))) for p in P], [(distance(p, true), len(true)) for p in P]


def report(title, R, weights=None):
    F, S, E = zip(*R)
    n = len(F)

    def score(pick, ids=range(n)):
        a, e = (np.array([v[i][pick[i]] for i in ids]).sum(0) for v in (S, E))
        return 200 * a[0] / (a[1] + a[2]), 100 * e[0] / e[1]

    print(f"\n{title}: {n} sentences, {np.mean([len(f) for f in F]):.1f} different candidates each")
    show = lambda a, pick: print(f"   {a:26s} F1 {score(pick)[0]:5.1f}  WER {score(pick)[1]:5.1f}")
    if weights is not None:
        show("beam", [0] * n)
    show("oracle", [int(np.argmax([h / (a + b) for h, a, b in s])) for s in S])
    for a, k in (("agreement", 0), ("most often drawn", 1), ("listener", 2)):
        show(a, [int(np.argmax(f[:, k])) for f in F])
    Z = [(f - f.mean(0)) / (f.std(0) + 1e-6) for f in F]
    grid = [np.array(g) for g in product((0, 0.5, 1), (0, 0.5, 1), (0, 0.25, 0.5, 1, 2), (-0.5, 0, 0.5)) if any(g[:3])]
    half, P, best = np.random.default_rng(2).permutation(n) % 2, {}, {}
    for a, G in (("mixed without listener", [g for g in grid if g[2] == 0]), ("mixed with listener", grid)):
        choice = {tuple(g): [int(np.argmax(z @ g)) for z in Z] for g in (G if weights is None else [weights[a]])}
        P[a] = [0] * n
        for h in (0, 1):
            g = max(choice, key=lambda g: score(choice[g], np.flatnonzero(half == h))[0])
            for i in np.flatnonzero(half != h):
                P[a][i] = choice[g][i]
        best[a] = max(choice, key=lambda g: score(choice[g])[0])
        show(a, P[a])
        print("        weights", best[a])
    d = []
    for i in np.random.default_rng(3).integers(0, n, (1000, n)):
        d.append(score(P["mixed with listener"], i)[0] - score(P["mixed without listener"], i)[0])
    print(f"   the listener adds, F1: {np.mean(d):+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}]")
    return best


def main(run, drawn, risk):
    run, tr, va, d = Path(run), split("csl", "train"), split("csl"), pack("csl")
    named = json.loads((run / "signs.json").read_text())
    count, names = Counter(g for q in named.values() for g in {z[0] for z in q}), {}
    for r in (tr.inputs[i] for i in range(len(tr.inputs))):
        q = [g if count[g] >= 5 else RARE for g, _, _ in named.get(r["name"], [])]
        if len(q) > len(names.get(r["text"], [])):
            names[r["text"]] = q
    texts = sorted(json.loads((run / "train_plans.json").read_text()))  # the folds of cross_fit
    fold = np.random.default_rng(1).integers(0, 5, len(texts))
    D, pairs = json.loads(Path(drawn).read_text()), [(t, names[t]) for t in texts if names.get(t)]
    f = dict(zip(texts, fold))
    tables = Parallel(5)(delayed(ibm)([(t, p) for t, p in pairs if f[t] != k]) for k in range(5))
    full = ibm(pairs)

    def cands(q, first=()):
        c = Counter(tuple(z) for z in q if z)
        for z in first:
            c[tuple(z)] += 0
        order = [tuple(z) for z in first] + [z for z in c if z not in {tuple(y) for y in first}]
        return order, [c[z] for z in order]

    job = [(t, *cands(D[t]), *tables[f[t]], names[t], {}) for t, _ in pairs if t in D and any(D[t])]
    best = report("training sentences, one unseen planner, against names", Parallel(8, batch_size=32)(delayed(sentence)(*j) for j in job))
    vote = defaultdict(Counter)
    for n, w in zip(d["names"], d["windows"]):
        for g, a, b in named[n]:
            for h, u, v in w:
                if min(b, v) > max(a, u):
                    vote[g][h] += min(b, v) - max(a, u)
    word = {g: v.most_common(1)[0][0] for g, v in vote.items()}
    K = json.loads(Path(risk).read_text())
    ref = {x["text"]: x["gloss"].split() for x in va.inputs}
    job = [(t, *cands(q, [b]), *full, ref[t], word) for t, q, b in zip(K["texts"], K["drawn"], K["beam"]) if b]
    report("validation, five planners, against glosses; weights from the training sentences", Parallel(8, batch_size=32)(delayed(sentence)(*j) for j in job), best)


if __name__ == "__main__":
    main(*sys.argv[1:])
