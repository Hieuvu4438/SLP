"""Do the nearest training sentences know signs that the plan does not? (CPU, validation; the glosses are the target, diagnosis only)

Candidates of a sentence: the signs of its plan and all names in the 10 nearest training sentences (names mapped to glosses as in
`plan_errors.py`). A logistic regression says whether a candidate is in the reference; five folds over the sentences, and the
threshold comes from the training folds. Rows add features step by step, so what the neighbours add stands by itself:
the F1 of the set of signs, with a 95 % interval of the gain over "plan + words" (paired over the sentences).
A gain under 1 point stops the idea.
usage: near_signs.py <corpus> <run>
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
from kit import pack, split
from sklearn.linear_model import LogisticRegression


def main(c, run):
    run, va, d = Path(run), split(c), pack(c)
    signs = json.loads((run / "signs.json").read_text())
    vote = collections.defaultdict(collections.Counter)
    for name, w in zip(d["names"], d["windows"]):
        for g, a, b in signs[name]:
            for h, u, v in w:
                if min(b, v) > max(a, u):
                    vote[g][h] += min(b, v) - max(a, u)
    word = {g: v.most_common(1)[0][0] for g, v in vote.items()}
    flat = (lambda t: t.replace(" ", "")) if c == "csl" else (lambda t: t)
    gram = (lambda s: {s[i : i + k] for k in (1, 2, 3) for i in range(len(s) - k + 1)}) if c == "csl" else (lambda s: set(s.split()) | {" ".join(q) for q in zip(s.split(), s.split()[1:])})
    text = {}
    for t, n in zip(d["texts"], d["names"]):
        text.setdefault(flat(t), {word.get(g, g) for g, *_ in signs[n]})
    keys, G = list(text), [gram(t) for t in text]
    df = collections.Counter(q for g in G for q in g)
    idf = {q: np.log(len(keys) / v) for q, v in df.items()}
    norm = np.array([np.sqrt(sum(idf[q] ** 2 for q in g)) + 1e-9 for g in G])
    inv, pair, has = collections.defaultdict(list), collections.Counter(), collections.Counter()
    for i, g in enumerate(G):
        for q in g:
            inv[q].append(i)
            for s in text[keys[i]]:
                pair[q, s] += 1
        has.update(text[keys[i]])
    plans = {r["name"]: r for r in json.loads((run / "plans.json").read_text())}
    rows, target, who, truth = [], [], [], []
    for k, x in enumerate(va.inputs):
        t, ref, r = flat(x["text"]), set(x["gloss"].split()), plans[x["name"]]
        plan = {}
        for j, g in enumerate(r["signs"]):
            p = float(r["p"][j])
            plan[word.get(g, g)] = max(p, plan.get(word.get(g, g), 0))
        q, s = gram(t), np.zeros(len(keys))
        for z in q:
            for i in inv.get(z, ()):
                s[i] += idf[z] ** 2
        s /= norm * np.sqrt(sum(idf.get(z, np.log(len(keys))) ** 2 for z in q))
        top = np.argsort(-s)[:10]
        near = collections.defaultdict(float)
        for i in top:
            for g in text[keys[i]]:
                near[g] += s[i]
        first = text[keys[top[0]]]
        truth.append(len(ref))
        for g in set(plan) | set(near):
            lex = max((pair[z, g] / df[z] for z in q if df.get(z, 0) >= 3), default=0)
            rows.append([g in plan, plan.get(g, 0), len(plan), g.lower() in t.lower(), lex, np.log(has[g] + 1), near[g], near[g] / (s[top].sum() + 1e-9), g in first, s[top[0]], (g in plan) * near[g]])
            target.append(g in ref)
            who.append(k)
    X, y, who, truth = np.array(rows, float), np.array(target), np.array(who), np.array(truth)
    fold = np.random.default_rng(0).integers(0, 5, len(truth))[who]
    kinds = {"plan as it is": None, "plan": [0, 1, 2], "plan + words": [0, 1, 2, 3, 4, 5], "plan + words + neighbours": list(range(11)), "neighbours + words, no plan": [3, 4, 5, 6, 7, 8, 9]}
    f1 = lambda m, i=slice(None): 200 * m[i, 0].sum() / (m[i, 1].sum() + truth[i].sum())
    M = {}
    for name, f in kinds.items():
        say = X[:, 0] > 0
        if f is not None:
            for v in range(5):
                a, b = fold != v, fold == v
                mu, sd = X[a][:, f].mean(0), X[a][:, f].std(0) + 1e-9
                m = LogisticRegression(max_iter=2000).fit((X[a][:, f] - mu) / sd, y[a])
                p = m.predict_proba((X[a][:, f] - mu) / sd)[:, 1]
                n = truth[np.unique(who[a])].sum()
                h = max(np.linspace(0.05, 0.8, 76), key=lambda h: 2 * (y[a] & (p > h)).sum() / ((p > h).sum() + n))
                say[b] = m.predict_proba((X[b][:, f] - mu) / sd)[:, 1] > h
        M[name] = np.stack([np.bincount(who, y & say, len(truth)), np.bincount(who, say, len(truth))], 1)
        print(f"   {name:30s} F1 {f1(M[name]):5.1f} | signs said {M[name][:, 1].sum():.0f}, right {M[name][:, 0].sum():.0f} of {truth.sum()}")
    R = np.random.default_rng(1).integers(0, len(truth), (2000, len(truth)))
    g = [f1(M["plan + words + neighbours"], i) - f1(M["plan + words"], i) for i in R]
    print(f"{c}: what the neighbours add: {f1(M['plan + words + neighbours']) - f1(M['plan + words']):+.2f} [{np.quantile(g, .025):+.2f}, {np.quantile(g, .975):+.2f}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
