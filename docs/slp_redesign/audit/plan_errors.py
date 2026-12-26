"""What kind of mistakes do the plans make? (CPU, validation; the glosses are used for scoring only)

A planned name counts as the gloss that is signed in the training frames it was found in (largest overlap of the windows).
Every sign of the reference is: planned in order | planned, other place | missing. Missing ones by where they could have come from.
Also: what the nearest training sentences would have given (F1 of their glosses), and an oracle that picks the best of k.
usage: plan_errors.py <corpus> <run>
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
from kit import pack, split
from recog import align


def f1(h, r):
    n = sum((collections.Counter(h) & collections.Counter(r)).values())
    return n, len(h), len(r)


def main(c, run):
    run, va, d = Path(run), split(c), pack(c)
    signs = json.loads((run / "signs.json").read_text())
    vote = collections.defaultdict(collections.Counter)
    for name, w, x in zip(d["names"], d["windows"], d["off"][1:] - d["off"][:-1]):
        for g, a, b in signs[name]:
            for h, u, v in w:
                o = min(b, v) - max(a, u)
                if o > 0:
                    vote[g][h] += o
    word = {g: v.most_common(1)[0][0] for g, v in vote.items()}
    pure = np.mean([v.most_common(1)[0][1] / sum(v.values()) for v in vote.values()])
    seen = collections.Counter(g for q in d["gloss"] for g in q)
    plans = {r["name"]: r["signs"] for r in json.loads((run / "plans.json").read_text())}
    share, n = collections.Counter(), 0
    H = [[word.get(g, g) for g in plans[x["name"]]] for x in va.inputs]
    R = [x["gloss"].split() for x in va.inputs]
    T = [x["text"].replace(" ", "") if c == "csl" else x["text"] for x in va.inputs]
    extra = collections.Counter()
    for h, r, t in zip(H, R, T):
        hit, have = set(align(h, r)[1]), collections.Counter(h) - collections.Counter(r[k] for k in align(h, r)[1])
        n += len(r)
        for k, g in enumerate(r):
            if k in hit:
                share["planned, in order"] += 1
            elif have[g]:
                have[g] -= 1
                share["planned, other place"] += 1
            elif seen[g] < 5:
                share["missing: fewer than 5 in training"] += 1
            elif g.lower() in t.lower():
                share["missing: the word itself is in the sentence"] += 1
            else:
                share["missing: not a word of the sentence"] += 1
        extra["words planned"] += len(h)
        extra["right"] += len(hit)
    print(f"{c}: {len(word)} names, mean purity {pure:.2f}; {n} signs in the reference")
    for k, v in share.most_common():
        print(f"   {k:48s} {100 * v / n:5.1f} %")
    print(f"   planned {extra['words planned']}, right and in order {extra['right']}")
    a = np.array([f1(h, r) for h, r in zip(H, R)]).sum(0)
    wer = sum(align(h, r)[0] for h, r in zip(H, R)) / n
    print(f"   F1 {200 * a[0] / (a[1] + a[2]):.1f}, WER {100 * wer:.1f}")
    # neighbours by overlap of character (csl) or word n-grams
    gram = (lambda s: [s[i : i + k] for k in (1, 2, 3) for i in range(len(s) - k + 1)]) if c == "csl" else (lambda s: s.split() + [" ".join(q) for q in zip(s.split(), s.split()[1:])])
    text = {}
    for t, g in zip(d["texts"], d["gloss"]):
        text.setdefault(t.replace(" ", "") if c == "csl" else t, g)
    keys = list(text)
    df = collections.Counter(q for t in keys for q in set(gram(t)))
    idf = {q: np.log(len(keys) / v) for q, v in df.items()}
    inv = collections.defaultdict(list)
    vec = []
    for i, t in enumerate(keys):
        s = {q: idf[q] for q in set(gram(t))}
        vec.append(np.sqrt(sum(v * v for v in s.values())) + 1e-9)
        for q in s:
            inv[q].append(i)
    out, near = collections.defaultdict(list), []
    for t, r, h in zip(T, R, H):
        s, z = collections.Counter(), {q: idf.get(q, np.log(len(keys))) for q in set(gram(t))}
        for q, v in z.items():
            for i in inv.get(q, ()):
                s[i] += v * v
        z = np.sqrt(sum(v * v for v in z.values()))
        top = sorted(((v / vec[i] / z, i) for i, v in s.items()), reverse=True)[:10]
        near.append(top[0][0])
        q = [f1(text[keys[i]], r) for _, i in top]
        out["nearest"].append(q[0])
        out["best of 10 (oracle)"].append(max(q, key=lambda v: v[0] / (v[1] + v[2])))
        out["plan"].append(f1(h, r))
        pool = collections.Counter(g for _, i in top for g in set(text[keys[i]]))
        out["reference signs found among the 10"].append((sum(g in pool for g in r), 0, len(r)))
        out["... or in the plan"].append((sum(g in pool or g in h for g in r), 0, len(r)))
    near = np.array(near)
    for k, v in out.items():
        a = np.array(v)
        s = a.sum(0)
        val = lambda m: 100 * a[m].sum(0)[0] / a[m].sum(0)[2] if s[1] == 0 else 200 * a[m].sum(0)[0] / (a[m].sum(0)[1] + a[m].sum(0)[2])
        print(f"   {k:38s} {val(np.ones(len(a), bool)):5.1f} | by similarity of the nearest sentence, thirds: " + " ".join(f"{val(m):5.1f}" for m in np.array([near <= np.quantile(near, 1 / 3), (near > np.quantile(near, 1 / 3)) & (near <= np.quantile(near, 2 / 3)), near > np.quantile(near, 2 / 3)])))
    print("   similarity of the nearest sentence, 10/50/90 %:", np.percentile(near, [10, 50, 90]).round(2), "| same sentence in training:", round(100 * np.mean([t in text for t in T]), 1), "%")


if __name__ == "__main__":
    main(*sys.argv[1:])
