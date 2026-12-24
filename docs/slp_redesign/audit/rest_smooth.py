"""How should an arm change between signing and rest? Smoothing of the decision, and how the arm moves around it. (CPU)

rule  cut:decide:move:when   cut = probability threshold, decide = width of the moving average on the probability,
      move = frames of the arm's blend, when = mid (blend centred on the change) | early (arm at rest before the hand goes)
short = visits to the constant pose shorter than 8 frames per clip (left); jump = 99.9 % quantile of the wrist speed in
m/s over the reference's.
usage: rest_smooth.py <corpus> <cache name> <rule> [...] [--save]
"""

import sys

import numpy as np
import torch
from flicker import visits
from g2m4 import ARM, smooth, zero
from kit import ROOT, Scorer, save
from torch.nn import functional as F

HAND = [list(range(30, 75)), list(range(75, 120))]


def apply(x, flat, cut, decide, move, when):
    one = torch.ones(1, len(x), dtype=torch.bool)
    p = smooth(x[None, :, 133:135].sigmoid(), one, decide)[0]
    hard = (p > cut).float()
    if when == "early" and move > 1:
        soft = F.max_pool1d(hard.T[None], 2 * (move // 2) + 1, 1, move // 2)[0].T
        soft = smooth(soft[None], one, move)[0]
    else:
        soft = smooth(hard[None], one, move)[0]
    y = x[:, :133].clone()
    for s in (0, 1):
        y[:, HAND[s]] = (1 - hard[:, s, None]) * y[:, HAND[s]] + hard[:, s, None] * flat[HAND[s]]
        y[:, ARM[s]] = (1 - soft[:, s, None]) * y[:, ARM[s]] + soft[:, s, None] * x[:, 135 + 12 * s : 147 + 12 * s]
    return y.numpy(), hard


def main(c, name, *rules):
    keep = "--save" in rules
    S, X = Scorer(c), [x.float() for x in torch.load(ROOT / "cache" / f"{c}_{name}.pt")]
    flat, fps = zero().cpu(), 25 if c != "how2sign" else 24

    def fast(w):
        return np.quantile(np.concatenate([np.linalg.norm(np.diff(a, axis=0), axis=-1) for a in w]), 0.999, axis=0) * fps

    ref = fast(S.wg)
    for r in rules:
        if r == "--save":
            continue
        cut, decide, move, when = r.split(":")
        out = [apply(x, flat, float(cut), int(decide), int(move), when) for x in X]
        k = np.mean([sum(b - a < 8 for a, b in visits(h[:, 0].numpy() > 0)) for _, h in out])
        y = [a for a, _ in out]
        S(f"{name}_{r}", y, dict(rest=float(torch.cat([h[:, 0] for _, h in out]).mean()), short=float(k), jump=float((fast([S.wrists(q) for q in y]) / ref)[0])))
        if keep:
            save(f"{c}_{name}_{r.replace(':', '_')}", y)


if __name__ == "__main__":
    main(*sys.argv[1:])
