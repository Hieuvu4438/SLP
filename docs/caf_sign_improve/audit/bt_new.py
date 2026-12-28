"""Is content read only from sentences that the training split holds, too? BLEU-4 on validation sentences by how much of them is new. (CPU)

A sentence is `seen` if its text is a training sentence, `near` if a training sentence shares at least half of its word pairs, else `new`.
usage: bt_new.py <corpus> [tuned] <name> ...
"""

import json
import sys

import numpy as np

c, *names = sys.argv[1:]
kind = "tuned" if names[0] == "tuned" else "bt"
names, sys.argv = names[kind == "tuned" :], ["x"]
from bt_report import bleu, counts, units  # noqa: E402  (reads sys.argv when imported)
from kit import ROOT, split  # noqa: E402

d = json.loads((ROOT / "bt" / f"{c}_{kind}.json").read_text())
pairs = lambda t: set(zip(t, t[1:]))  # noqa: E731
train = {x["text"].strip().lower(): 0 for x in split(c, "train").inputs}
known, where = [pairs(units(c, t)) for t in train], {}
for k, q in enumerate(known):
    for g in q:
        where.setdefault(g, []).append(k)
group = []
for t in d["refs"]:
    own = pairs(units(c, t))
    hits = np.bincount([k for g in own for k in where.get(g, [])], minlength=len(known))
    group.append("seen" if t.strip().lower() in train else "near" if own and hits.max() >= len(own) / 2 else "new")
group, refs = np.array(group), [units(c, t) for t in d["refs"]]
print(f"{c}: " + ", ".join(f"{g} {np.mean(group == g):.1%}" for g in ("seen", "near", "new")))
for a in names:
    m = np.array([counts(units(c, h), r) for h, r in zip(d[a], refs)])
    print(f"{a:50s}" + "".join(f"  {g} {bleu(m[group == g], 4):6.2f}" for g in ("seen", "near", "new") if (group == g).any()), flush=True)
