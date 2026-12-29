"""Which signs does the plan of a new sentence miss? By how often training shows the sign, and by whether the sentence names it. (CPU, val; the annotators' glosses are read ONLY here)

usage: plan_errors.py <corpus>      reads outputs/caf_improve/plans/<corpus>.json and <corpus>_oracle.json
"""
import json
import sys
from collections import Counter, defaultdict

import kit
import numpy as np

def lcs(p, t):
    """positions of t that are met in order"""
    D = np.zeros((len(p) + 1, len(t) + 1), int)
    for i in range(1, len(p) + 1):
        for j in range(1, len(t) + 1):
            D[i, j] = max(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1] + (p[i - 1] == t[j - 1]))
    i, j, hit = len(p), len(t), set()
    while i and j:
        if p[i - 1] == t[j - 1] and D[i, j] == D[i - 1, j - 1] + 1:
            hit.add(j - 1)
            i, j = i - 1, j - 1
        elif D[i - 1, j] >= D[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return hit


if __name__ == "__main__":
    c = sys.argv[1]
    va, tr = kit.split(c), kit.split(c, "train") if "split" in dir(kit) else None
    P = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    O = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
    gt = [x["gloss"].split() for x in tr.inputs]
    sent = defaultdict(set)
    for x, g in zip(tr.inputs, gt):
        for w in set(g):
            sent[w].add(x["text"])
    seen = {w: len(s) for w, s in sent.items()}

    rows = []
    for x, p, o in zip(va.inputs, P, O):
        g = x["gloss"].split()
        if len(g) != len(o):  # a gloss without a name was dropped
            known = [w for w in g if w in seen]
            if len(known) != len(o):
                continue
            g = known
        bag, order = Counter(p), lcs(p, o)
        for j, (w, n) in enumerate(zip(g, o)):
            here = bag[n] > 0
            bag[n] -= here
            rows.append((seen.get(w, 0), w in x["text"], here, j in order))
    R = np.array(rows, float)
    drop = sum(len(x["gloss"].split()) for x in va.inputs)
    print(f"{c}: {len(R)} of {drop} signs of {len(va.inputs)} clips; in the plan {100 * R[:, 2].mean():.1f} %, in the right order {100 * R[:, 3].mean():.1f} %, written in the sentence {100 * R[:, 1].mean():.1f} %")
    un = Counter(w for x in va.inputs for w in x["gloss"].split() if w not in seen)
    print(f"   signs never seen in training: {sum(un.values())} ({100 * sum(un.values()) / drop:.1f} %)")
    B = [0, 3, 10, 30, 100, 300, 1000, 10**9]
    tot = (1 - R[:, 2]).sum()
    print("   training sentences with the sign | share of signs | in the plan % | in order % | in the plan if the sentence writes it / does not | share of all misses %")
    for a, b in zip(B, B[1:]):
        m = (R[:, 0] >= a) & (R[:, 0] < b)
        if m.sum():
            q = lambda k: 100 * R[m & (R[:, 1] == k), 2].mean() if (m & (R[:, 1] == k)).sum() else np.nan  # noqa: E731
            print(f"   {a:5d}-{b if b < 10**9 else 'more':>5} | {100 * m.mean():5.1f} | {100 * R[m, 2].mean():5.1f} | {100 * R[m, 3].mean():5.1f} | {q(1):5.1f} / {q(0):5.1f} | {100 * (1 - R[m, 2]).sum() / tot:5.1f}")
