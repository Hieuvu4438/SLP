"""BLEU of the back-translations, paired bootstrap over distinct sentences against V23 or a named arm. (CPU)

usage: bt_report.py <corpus ...> [ref=<arm>]
"""

import collections
import json
import math
import re
import sys

import numpy as np
from common import OUT


def units(c, t):
    t = re.sub(r"[\s，。？！、,.?!:;\"“”]", "", t) if c == "csl" else " ".join(re.findall(r"[a-z0-9']+", t.lower()))
    return list(t) if c == "csl" else t.split()


def counts(h, r):
    o = [len(h), len(r)]
    for n in range(1, 5):
        a, b = (collections.Counter(tuple(x[i : i + n]) for i in range(len(x) - n + 1)) for x in (h, r))
        o += [sum((a & b).values()), max(0, len(h) - n + 1)]
    return o


def bleu(m, n):
    s = m.sum(0)
    if min(s[2 + 2 * k] for k in range(n)) == 0:
        return 0.0
    p = sum(math.log(s[2 + 2 * k] / s[3 + 2 * k]) for k in range(n)) / n
    return 100 * math.exp(p + min(0.0, 1 - s[1] / s[0]))


rng = np.random.default_rng(0)
base = next((a[4:] for a in sys.argv[1:] if a.startswith("ref=")), "v23")
for c in (a for a in sys.argv[1:] if "=" not in a):
    d = json.loads((OUT / f"{c}_bt.json").read_text())
    ref = [units(c, t) for t in d["refs"]]
    st = {a: np.array([counts(units(c, h), r) for h, r in zip(d[a], ref)]) for a in d if a not in ("names", "refs")}
    _, group = np.unique(d["refs"], return_inverse=True)  # several signers perform the same sentence
    rows = np.split(np.argsort(group, kind="stable"), np.cumsum(np.bincount(group))[:-1])
    boot = [np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))]) for _ in range(1000)]
    for a, m in st.items():
        q = [bleu(m[b], 4) - bleu(st[base][b], 4) for b in boot]
        print(f"{c} {a:12s} BLEU-1 {bleu(m, 1):6.2f}  BLEU-4 {bleu(m, 4):6.2f}  minus {base} [{np.quantile(q, .025):+.2f}, {np.quantile(q, .975):+.2f}]  length {m[:, 0].sum() / m[:, 1].sum():.2f}")
