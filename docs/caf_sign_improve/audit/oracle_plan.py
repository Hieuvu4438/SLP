"""ORACLE plans for diagnosis: the true signs of a validation clip, written in the gloss-free names that the network was trained with.

A gloss becomes the name that most often covers it in the TRAINING clips. Never for reported results.
usage: oracle_plan.py <corpus> [plans]     -> outputs/caf_improve/plans/<corpus>_oracle.json {val: [[name, ...], ...]}
With a file of plans {"clip number": [glosses, ...]} of a planner that learned from glosses: -> <corpus>_glossplan.json, what a sentence alone can give.
"""

import json
import sys
from collections import Counter, defaultdict

import kit

c = sys.argv[1]
va, d = kit.split(c), kit.pack(c)
plan = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
over = defaultdict(Counter)
for n, w, u, v in zip(d["names"], d["windows"], d["off"], d["off"][1:]):
    for g, a, e in w:
        o = [(min(e / (v - u), y) - max(a / (v - u), x), name) for name, x, y in plan["train"][n]]
        if o and max(o)[0] > 0:
            over[g][max(o)[1]] += 1
name = {g: m.most_common(1)[0][0] for g, m in over.items()}
gloss = [x["gloss"].split() for x in va.inputs]
kind = "oracle"
if len(sys.argv) > 2:
    kind, told, true = "glossplan", json.load(open(sys.argv[2])), gloss
    gloss = [told[str(i)][0] if isinstance(told[str(i)][0], list) else told[str(i)] for i in range(len(true))]
    hit = sum(sum((Counter(p) & Counter(q)).values()) for p, q in zip(gloss, true))
    print(f"the planner finds {100 * hit / sum(map(len, true)):.1f} % of the glosses, {100 * hit / sum(map(len, gloss)):.1f} % of its signs are right")
out = [[name[g] for g in q if g in name] or p for q, p in zip(gloss, plan["val"])]
json.dump(dict(val=out), open(f"outputs/caf_improve/plans/{c}_{kind}.json", "w"), ensure_ascii=False)
share = sum(m.most_common(1)[0][1] for m in over.values()) / sum(sum(m.values()) for m in over.values())
print(f"{c}: {len(name)} glosses have a name, the name covers {100 * share:.1f} % of the uses; signs per clip {sum(map(len, out)) / len(out):.1f}, plan {sum(map(len, plan['val'])) / len(out):.1f}, gloss {sum(map(len, gloss)) / len(out):.1f}")
print([(a, b) for a, b in zip(gloss[:3], out[:3])])
