"""How much of the validation gloss does a plan reach? Glosses only check: every name of a self-made plan stands for the
sign it goes with most in the training clips. (CPU)

usage: plan_check.py <corpus> <plan name>[:<windows>] [...]     windows: training names that give the ties, default the
plan's own; "words" = the content words of the sentence; "gloss:<plan>" = a plan made of glosses, no ties needed
"""

import sys

import numpy as np
import torch
from content import content
from g2m4 import load_plan
from kit import ROOT, pack
from selfgloss import ties


def main(c, *names):
    d, v = pack(c), pack(c, "val")
    G = v["gloss"]
    for name in names:
        name, _, win = name.partition(":")
        if name == "gloss":
            P, best, name = [q for q, _ in load_plan(c, win)], None, f"gloss planner {win}"
        elif name == "words":
            P, best = [content(c, t) for t in v["texts"]], ties([content(c, t) for t in d["texts"]], d["gloss"])
        else:
            w = torch.load(ROOT / "cache" / f"{c}_{win or name}.pt", weights_only=False)
            P, best = [q for q, _ in load_plan(c, name)], ties([[x[0] for x in q or []] for q in w], d["gloss"])
        Z = [[best.get(q) for q in p if q in best] if best else p for p in P]
        hit = sum(len(set(z) & set(g)) for z, g in zip(Z, G))
        err = np.sum([distance(z, g) for z, g in zip(Z, G)])
        print(f"{c} {name}: {np.mean([len(p) for p in P]):.2f} names per clip (gloss {np.mean([len(g) for g in G]):.2f}) | signs of the gloss reached {100 * hit / sum(len(set(g)) for g in G):.1f}%, right {100 * hit / sum(len(set(z)) for z in Z):.1f}%, WER {100 * err / sum(map(len, G)):.1f}", flush=True)


def distance(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        e, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            e, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, e + (x != y))
    return d[-1]


if __name__ == "__main__":
    main(*sys.argv[1:])
