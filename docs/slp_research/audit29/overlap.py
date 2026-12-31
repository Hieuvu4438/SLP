"""How many validation sentences also stand in the training split, word for word? And how close is Residual on them? (CPU, validation)
usage: overlap.py <corpus> <name=file.npz> ..."""
import sys
from collections import Counter

import kit
import numpy as np
from fast import body_hands, pairs
from kin import load, points

c = sys.argv[1]
n = Counter(x["text"] for x in kit.split(c, "train").inputs)
va = [x["text"] for x in kit.split(c).inputs]
k = np.array([n[t] for t in va])
print(f"{c}: {sum(n.values())} training clips of {len(n)} sentences; validation {len(va)} clips of {len(set(va))} sentences, {int((k > 0).sum())} clips have their sentence in training, {sum(v > 1 for v in Counter(va).values())} sentences occur more than once in validation", flush=True)
if (k > 0).sum() > 20:
    o, b, h, ids = load(c, "GT")
    r = np.arange(len(ids))
    old = k[[int(i) for i in ids]] > 0
    for q in sys.argv[2:]:
        name, f = q.split("=")
        z = np.load(f)
        J = points([z[str(int(i))] for i in ids])
        p = np.cumsum([0] + [len(x[0]) for x in J])
        s = body_hands(pairs(np.concatenate([x[0] for x in J]).astype(np.float32), np.concatenate([x[1] for x in J]).astype(np.float32), p, b, h, o, r, r))
        print(f"{name}: sentence known {s[old].mean(0).round(3)} new {s[~old].mean(0).round(3)}", flush=True)
