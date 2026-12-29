"""What does a planner that learned from true glosses still miss on new CSL sentences? No name noise here. (CPU, val, glosses for diagnosis only)"""
import json
import sys
from collections import Counter, defaultdict

import kit
import numpy as np
from plan_errors import lcs  # noqa: F401

c = "csl"
va, tr = kit.split(c), kit.split(c, "train")
T = json.load(open("outputs/slp_redesign/plan/csl_plan.json"))
T = T.get("val", T)
told = [T[str(i)] if isinstance(T, dict) else T[i] for i in range(len(va.inputs))]
told = [t[0] if t and isinstance(t[0], list) else t for t in told]
sent = defaultdict(set)
for x in tr.inputs:
    for w in set(x["gloss"].split()):
        sent[w].add(x["text"])
done, R, miss, sub = set(), [], Counter(), Counter()
exact = 0
for x, p in zip(va.inputs, told):
    if x["text"] in done:
        continue
    done.add(x["text"])
    g = x["gloss"].split()
    exact += g == p
    bag, order = Counter(p), lcs(p, g)
    extra = Counter(p) - Counter(g)
    for j, w in enumerate(g):
        here = bag[w] > 0
        bag[w] -= here
        R.append((len(sent[w]), w in x["text"], here, j in order))
        if not here:
            miss[w] += 1
            if extra:
                sub[(w, *sorted(extra)[:2])] += 1
R = np.array(R, float)
print(f"{len(done)} new sentences, exact plans {100 * exact / len(done):.1f} %; signs found {100 * R[:, 2].mean():.1f} %, in order {100 * R[:, 3].mean():.1f} %")
for a, b in ((0, 3), (3, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, 10**9)):
    m = (R[:, 0] >= a) & (R[:, 0] < b)
    if m.sum():
        q = lambda k: 100 * R[m & (R[:, 1] == k), 2].mean()  # noqa: E731
        print(f"   seen in {a:4d}-{b if b < 10**9 else 'more'} sentences | {100 * m.mean():5.1f} % of signs | found {100 * R[m, 2].mean():5.1f} | in order {100 * R[m, 3].mean():5.1f} | written {q(1):5.1f}, not written {q(0):5.1f} | share of misses {100 * (1 - R[m, 2]).sum() / (1 - R[:, 2]).sum():5.1f}")
print("most missed:", miss.most_common(40))
for x, p in list({x["text"]: (x, p) for x, p in zip(va.inputs, told)}.values())[:14]:
    print("  ", x["text"], "| true:", x["gloss"], "| told:", " ".join(p))
