"""Curves and evidence of a corpus from the networks that have not seen the clips. (CPU)

usage: merge_parts.py <corpus> <tag> <folds>      reads <corpus>_<tag><k>_curves.pt and _null.npz, writes <corpus>_<tag>x_curves.pt and _null.npz
The curves of the CTC reader, which has seen every training clip, are left out (nan).
Every curve is brought to z scores of its own network first: (likeness - mean peak in clips without the word) / spread.
"""

import sys

import numpy as np
import torch
from ground import OUT

c, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
names, train, own, other = [], [], None, None
for k in range(n):
    d = torch.load(OUT / f"{c}_{tag}{k}_curves.pt", weights_only=False)
    f = np.load(OUT / f"{c}_{tag}{k}_null.npz")
    null = {str(w): (float(m), max(float(s), 1e-3)) for w, m, s in zip(f["words"], f["mean"], f["sd"])}

    def z(q, null=null):
        g, size, a, b = q
        m = np.array([null[w] for w in g], np.float32).reshape(-1, 2)
        return g, size, ((a.astype(np.float32) - m[:, :1]) / m[:, 1:]).astype(np.float16) if len(g) else a, b

    names += d["names"]
    train += [z(q)[:3] + (np.full_like(q[3], np.nan),) for q in d["train"]]
    o, p = [z(q) for q in d["own"]], [z(q) for q in d["other"]]
    mean = lambda A, B, k=k: [(x[0], x[1], (x[2].astype(np.float32) * k + y[2].astype(np.float32)) / (k + 1), x[3]) for x, y in zip(A, B)]  # noqa: E731
    own, other = (o, p) if own is None else (mean(own, o), mean(other, p))
assert len(set(names)) == len(names)
torch.save(dict(names=names, train=train, own=own, other=other), OUT / f"{c}_{tag}x_curves.pt")
words = sorted({w for q in train for w in q[0]})
np.savez(OUT / f"{c}_{tag}x_null.npz", words=np.array(words), mean=np.zeros(len(words)), sd=np.ones(len(words)))
print("clips", len(names))
