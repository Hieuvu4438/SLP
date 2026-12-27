"""Of the signs in the reference, which are shown: those the sentence names, or those it does not? (CPU, validation, gloss only for diagnosis)

A gloss has the gloss-free name of oracle_plan.py. "in the sentence" = this name is in the plan that the sentence gives.
Outputs drawn from the TRUE order are read in the same groups: there every sign was asked for by its name.
usage: named.py <corpus> <output> ...      (names as in parts.outputs)
"""

import json
import sys
from collections import Counter

import kit
import numpy as np
import torch
from parts import outputs
from recog import align, batched, collate, greedy

c, names = sys.argv[1], sys.argv[2:]
torch.set_num_threads(6)
va, fk = kit.split(c), kit.fk_model("cpu")
net, ix = kit.Judge(c).net["judge"]
load = lambda f: json.load(open(f"outputs/caf_improve/plans/{c}{f}.json"))  # noqa: E731
plan, true, train = load("")["val"], load("_oracle")["val"], load("")["train"]
gloss = [x["gloss"].split() for x in va.inputs]
name = {}
for q, p in zip(gloss, true):
    if len(q) == len(p):
        name |= dict(zip(q, p))
uses = Counter(w for q in train.values() for w in {g for g, *_ in q})
flat = [(i, k, g) for i, q in enumerate(gloss) for k, g in enumerate(q)]
said = np.array([name.get(g) in plan[i] for i, _, g in flat])
has = np.array([g in name for *_, g in flat])
often = np.array([uses[name.get(g)] for *_, g in flat])
hits = {}
for s in ("GT", *names):
    z = outputs(c, s, va)
    ids = sorted(z)
    ft, hit = batched(fk, [np.asarray(z[i], np.float32) for i in ids]), set()
    with torch.no_grad():
        for a in range(0, len(ids), 32):
            lp, n = net(*collate(ft[a : a + 32]))
            for i, h in zip(ids[a : a + 32], greedy(lp, n)):
                hit |= {(i, k) for k in align(h, [ix.get(g, -1) for g in gloss[i]])[1]}
    hits[s] = np.array([(i, k) in hit for i, k, _ in flat])
    print(f"{s}: {100 * hits[s].mean():.1f} %", flush=True)
rows = {"all": said | True, "named by the sentence": said & has, "not named by it": ~said & has, "without a name": ~has}
for a, b in ((0, 30), (30, 100), (100, 400), (400, 10**9)):
    m = (often >= a) & (often < b) & has
    rows[f"named, name in {a}-{b if b < 10**9 else ''} clips"] = said & m
    rows[f"not named, name in {a}-{b if b < 10**9 else ''} clips"] = ~said & m
print(f"{c}: {len(flat)} signs in {len(gloss)} clips, {len(name)} glosses with a name\n{'':38s}{'signs':>7}{'share':>7}" + "".join(f"{n.split('anchor_')[-1][-16:]:>18}" for n in hits))
for k, m in rows.items():
    print(f"{k:38s}{m.sum():7d}{100 * m.mean():7.1f}" + "".join(f"{100 * v[m].mean():18.1f}" for v in hits.values()), flush=True)
