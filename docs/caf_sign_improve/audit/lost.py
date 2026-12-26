"""Which signs are lost: missing in the plan, rare in training, or planned and still not shown? (CPU, validation, gloss only for diagnosis)

usage: lost.py <corpus> <output> ...
A sign counts as planned if its gloss, without digits and marks, is one of the names in the plan (exact) - for self-found names a lower bound.
"""

import json
import re
import sys
from collections import Counter

import kit
import numpy as np
import torch
from parts import outputs
from recog import align, batched, collate, greedy

c, names = sys.argv[1], sys.argv[2:]
torch.set_num_threads(8)
va, tr, fk = kit.split(c), kit.split(c, "train"), kit.fk_model("cpu")
net, ix = kit.Judge(c).net["judge"]
plan = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
clean = lambda g: re.sub(r"[^\w]|\d+$", "", g).lower()
seen = Counter(g for x in tr.inputs for g in set(x["gloss"].split()))
gloss = [x["gloss"].split() for x in va.inputs]
known = [set(map(clean, p)) for p in plan]
flat = [(i, k, g) for i, q in enumerate(gloss) for k, g in enumerate(q)]
planned = np.array([clean(g) in known[i] for i, _, g in flat])
count = np.array([seen[g] for *_, g in flat])
hits = {}
for name in ("GT", *names):
    z = outputs(c, name, va)
    ids = sorted(z)
    ft, hit = batched(fk, [np.asarray(z[i], np.float32) for i in ids]), set()
    with torch.no_grad():
        for s in range(0, len(ids), 32):
            lp, n = net(*collate(ft[s : s + 32]))
            for i, h in zip(ids[s : s + 32], greedy(lp, n)):
                hit |= {(i, k) for k in align(h, [ix.get(g, -1) for g in gloss[i]])[1]}
    hits[name] = np.array([(i, k) in hit for i, k, _ in flat])
print(f"{'':34s}{'signs':>8}{'of all %':>10}" + "".join(f"{n.split('_', 1)[-1]:>14}" for n in hits))
rows = {"all": planned | True, "planned": planned, "not planned": ~planned}
for a, b in ((0, 10), (10, 50), (50, 200), (200, 10**9)):
    rows[f"planned, in {a}-{b if b < 10**9 else ''} train clips"] = planned & (count >= a) & (count < b)
rows["planned and read in the real clip"] = planned & hits["GT"]
for k, m in rows.items():
    print(f"{k:34s}{m.sum():8d}{100 * m.mean():10.1f}" + "".join(f"{100 * v[m].mean():14.1f}" for v in hits.values()), flush=True)
