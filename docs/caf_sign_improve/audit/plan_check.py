"""How good are the plans that the motion network is given? (CPU, validation; gloss only for diagnosis)   usage: plan_check.py <corpus>"""

import json
import re
import sys
from collections import Counter

import kit

c = sys.argv[1]
va, tr = kit.split(c), kit.split(c, "train")
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
print({k: (type(v).__name__, len(v), str(next(iter(v.items())) if isinstance(v, dict) else v[0])[:160]) for k, v in f.items() if hasattr(v, "__len__") and len(v)})
print("train input keys", list(tr.inputs[0]))


def clean(g):
    return re.sub(r"[^\w]|\d+$", "", g).lower()


def score(P, G):
    h = sum(sum((Counter(p) & Counter(g)).values()) for p, g in zip(P, G))
    n, m = sum(map(len, P)), sum(map(len, G))
    return f"recall {100 * h / m:.1f} precision {100 * h / max(n, 1):.1f}, names per clip {n / len(P):.1f}, gloss per clip {m / len(G):.1f}"


G = [[clean(g) for g in x["gloss"].split()] for x in va.inputs]
P = [[clean(g) for g in p] for p in f["val"]]
text = {x["text"] for x in tr.inputs}
print("validation sentences that are also in train:", sum(x["text"] in text for x in va.inputs), "of", len(va.inputs))
print("validation plan:", score(P, G))
miss, tot = Counter(), Counter(g for q in G for g in q)
for p, g in zip(P, G):
    miss.update(Counter(g) - Counter(p))
print("most missed (gloss, missed, all):", [(k, v, tot[k]) for k, v in miss.most_common(40)])
for i in (12, 95, 400, 481, 677, 700):
    if i < len(G):
        print(va.inputs[i]["text"], "| GLOSS", " ".join(G[i]), "| PLAN", " ".join(P[i]))
