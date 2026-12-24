"""Decode-time rule for an arm that may be at rest: how far to move from the signing pose to the rest pose, given its probability. (CPU)

weight = clip((p - a) / (b - a), 0, 1) on the cached raw rendering of rest_cut.py ([T,159] per clip).
"near" = share of left-hand frames within 0.6 of the constant pose; the reference has 0.184 without a hand.
usage: rest_blend.py <corpus> <cache name> <a:b> [...]
"""

import sys

import torch
from g2m4 import ARM, zero
from kit import ROOT, Scorer

HAND = [list(range(30, 75)), list(range(75, 120))]


def main(c, name, *rules):
    S, X = Scorer(c), [x.float() for x in torch.load(ROOT / "cache" / f"{c}_{name}.pt")]
    flat = zero().cpu()
    for r in rules:
        a, b = (float(v) for v in r.split(":"))
        out, near = [], []
        for x in X:
            y = x[:, :133].clone()
            for s in (0, 1):
                p = x[:, 133 + s].sigmoid()
                w = ((p - a) / max(b - a, 1e-6)).clamp(0, 1)[:, None] if b > a else (p > a).float()[:, None]
                y[:, HAND[s]] = (1 - w) * y[:, HAND[s]] + w * flat[HAND[s]]
                y[:, ARM[s]] = (1 - w) * y[:, ARM[s]] + w * x[:, 135 + 12 * s : 147 + 12 * s]
            out.append(y.numpy())
            near.append(((y[:, 30:75] - flat[30:75]) ** 2).mean(1).sqrt() < 0.6)
        S(f"{name}_blend{r}", out, dict(near=float(torch.cat(near).float().mean())))


if __name__ == "__main__":
    main(*sys.argv[1:])
