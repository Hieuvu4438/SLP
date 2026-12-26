"""What share of the words of a sentence leaves no trace in its clip? Validation clips, networks of ground.py that never saw them. (CPU)

z = (likeness of the word at its moment - mean peak of the word in clips without it) / its spread there. Two rules for the moment:
clip = the best moment of the whole clip; placed = the moments of all words of the sentence together, kept apart from each other (link.py).
Control: the words of another sentence of similar length on the same clip, for which nothing can be signed except by chance.
If a share u of the words is not signed, their z is spread as in the control: u = P(own z < t) / P(control z < t) for small t
(Storey 2002, the share of true null hypotheses).        usage: not_signed.py <corpus> ...
"""

import sys

import numpy as np
import torch
from link import place

from slp.planning.evidence import more_often

for c in sys.argv[1:]:
    Z = {(k, r): [] for k in ("own", "other") for r in ("clip", "placed")}
    for part in range(4):
        d = torch.load(f"outputs/caf_improve/ground/{c}_part{part}_curves.pt", weights_only=False)
        q = np.load(f"outputs/caf_improve/ground/{c}_part{part}_null.npz")
        null = {str(w): (float(m), float(s)) for w, m, s in zip(q["words"], q["mean"], q["sd"])}
        sa = np.mean([a.astype(np.float32).std(1).mean() for g, _, a, _ in d["train"][:4000] if len(g)])
        for k in ("own", "other"):
            for g, _n, a, _b in d[k]:
                if len(g):
                    a = np.stack([np.convolve(np.pad(r, 1, "edge"), np.ones(3) / 3, "valid") for r in a.astype(np.float32)])
                    at = place((a - a.mean(1, keepdims=True)) / sa, 99.0, 4.0)
                    norm = lambda v, w: (v - null[w][0]) / max(null[w][1], 1e-3)  # noqa: E731
                    Z[k, "clip"] += [norm(a[i].max(), w) for i, w in enumerate(g)]
                    Z[k, "placed"] += [norm(a[i, t], w) for i, (w, t) in enumerate(zip(g, at))]
    for r in ("clip", "placed"):
        own, other = np.array(Z["own", r]), np.array(Z["other", r])
        share = lambda t, o=own, x=other: (o < t).mean() / max((x < t).mean(), 1e-9)  # noqa: E731, B023
        print(f"{c:9s} {r:6s} words {len(own)} | z < 1: own {100 * (own < 1).mean():.1f} %, of another sentence {100 * (other < 1).mean():.1f} % | mean z {own.mean():.2f}, {other.mean():.2f}, sd {other.std():.2f} | own larger {100 * more_often(own, other):.1f} %"
              + " | not signed, from z < t: " + ", ".join(f"{t}: {100 * share(t):.0f} %" for t in (-1, -0.5, 0, 0.5, 1)), flush=True)
