"""Paired difference in Uni-Sign BLEU-4 to a reference system, sentences drawn again. (CPU)   usage: bt_pairs.py <corpus> [tuned] <reference> <name> ...   tuned = translations of reader_tune.py"""

import json
import sys
import numpy as np

c, *names = sys.argv[1:]
kind = "tuned" if names[0] == "tuned" else "bt"
ref, *names = names[kind == "tuned" :]
sys.argv = ["x"]
from bt_report import bleu, counts, units  # noqa: E402  (reads sys.argv when imported)
from kit import ROOT  # noqa: E402

d = json.loads((ROOT / "bt" / f"{c}_{kind}.json").read_text())
r = [units(c, t) for t in d["refs"]]
M = {a: np.array([counts(units(c, h), q) for h, q in zip(d[a], r)]) for a in (ref, *names)}
_, g = np.unique(d["refs"], return_inverse=True)
rows = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
rng = np.random.default_rng(0)
B = [np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))]) for _ in range(1000)]
for a in names:
    q = [bleu(M[a][b], 4) - bleu(M[ref][b], 4) for b in B]
    print(f"{a} - {ref}: BLEU-4 {bleu(M[a], 4) - bleu(M[ref], 4):+.2f} [{np.quantile(q, 0.025):+.2f}, {np.quantile(q, 0.975):+.2f}]")
