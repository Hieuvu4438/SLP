"""How right are the gloss-free names that the training clips got, and does their evidence tell? (CPU; glosses for diagnosis only)
The true signs of a training clip in the names of the network: a gloss becomes the name that most often covers it (as in oracle_plan.py).
usage: names_of_training.py csl [evidence file]"""
import json
import sys
from collections import Counter, defaultdict

import kit
import numpy as np
from plan_errors import lcs

c = sys.argv[1]
tr, d = kit.split(c, "train").inputs, kit.pack(c)
text = {x["name"]: x["text"] for x in tr}
gloss = {x["name"]: x["gloss"].split() for x in tr}
own = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"]
unseen = json.load(open(f"outputs/sign_residual_flow/plans/{c}.json"))["unseen"]
E = json.load(open(f"outputs/caf_improve/plans/{sys.argv[2] if len(sys.argv) > 2 else c + '_winx_evidence'}.json"))
over = defaultdict(Counter)
for n, w, u, v in zip(d["names"], d["windows"], d["off"], d["off"][1:]):
    for g, a, e in w:
        o = [(min(e / (v - u), y) - max(a / (v - u), x), name) for name, x, y in own[n]]
        if o and max(o)[0] > 0:
            over[g][max(o)[1]] += 1
name = {g: m.most_common(1)[0][0] for g, m in over.items()}
R, ev = Counter(), []
for n in own:
    if n not in gloss:
        continue
    q = [name[g] for g in gloss[n] if g in name]
    p = [g for g, *_ in own[n]]
    t = text[n]
    a, b = lcs(p, q), lcs(q, p)
    for j, g in enumerate(q):
        k = "written" if g in t else "unwritten"
        R["true " + k] += 1
        R["found " + k] += j in a
    s = unseen.get(t, [])
    a2 = lcs(s, q)
    for j, g in enumerate(q):
        R["planner found " + ("written" if g in t else "unwritten")] += j in a2
    e = E.get(n)
    for j, g in enumerate(p):
        k = "inside" if g in t else "outside"
        R["named " + k] += 1
        R["right " + k] += j in b
        if e and len(e) == len(p):
            ev.append((e[j], j in b, g in t))
print(c, dict(R))
for k in ("written", "unwritten"):
    print(f"true signs {k:9s}: {R['true ' + k]}, in the names of the clip {R['found ' + k] / R['true ' + k]:.3f}, in the plan of a planner that has not seen the sentence {R['planner found ' + k] / R['true ' + k]:.3f}")
for k in ("inside", "outside"):
    print(f"names {k} the sentence: {R['named ' + k]}, right {R['right ' + k] / R['named ' + k]:.3f}")
z = np.array(ev, float)
for k in (1, 0):
    m = z[z[:, 2] == k]
    q = np.quantile(m[:, 0], [0, .2, .4, .6, .8, 1])
    print("inside " if k else "outside", "share right by fifth of the evidence:", [round(m[(m[:, 0] >= x) & (m[:, 0] <= y), 1].mean(), 3) for x, y in zip(q, q[1:])], q.round(2))
