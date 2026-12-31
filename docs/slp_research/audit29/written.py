"""Do other wordings of a CSL sentence write the signs that the sentence itself does not? (CPU, val, glosses for diagnosis only)
A sign counts as written when its name stands in the text, as in gloss_misses.py. Control: as many wordings taken from other sentences, which shows what more
characters bring by chance. usage: written.py"""
import json
import sys

import kit
import numpy as np

c = "csl"
W = json.load(open(f"outputs/slp_research/reword/{c}_val.json"))
seen = {}
for x in kit.split(c).inputs:
    if x["text"] in W:
        seen.setdefault(x["text"], x["gloss"].split())
T = list(seen)
far = np.random.default_rng(0).permutation(len(T))
far = np.where(far == np.arange(len(T)), (far + 1) % len(T), far)
R = []
for t, f in zip(T, far):
    for w in seen[t]:
        R.append((w in t, any(w in q for q in W[t]), any(w in q for q in W[T[f]]), bool(W[t]) and w in W[t][0]))
R = np.array(R, float)
no = R[:, 0] == 0
print(f"{len(T)} sentences, {len(R)} signs; written in the sentence {100 * R[:, 0].mean():.1f} %, not written {100 * no.mean():.1f} %")
print(f"of those not written: in one other wording {100 * R[no, 3].mean():.1f} %, in any of three {100 * R[no, 1].mean():.1f} %, in the wordings of another sentence {100 * R[no, 2].mean():.1f} %")
print(f"of those written: kept by any wording {100 * R[~no, 1].mean():.1f} %, by the first {100 * R[~no, 3].mean():.1f} %")
if "show" in sys.argv:
    for t in T[:: len(T) // 12]:
        print("  ", t, "|", " ".join(seen[t]), "|", " / ".join(W[t]))
