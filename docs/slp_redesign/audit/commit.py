"""Commit only to signs the planner is fairly sure of: signs below the threshold keep their probability.

usage: commit.py <corpus> <checkpoint> [thresholds ...]     0 = every sign certain, 1.01 = every sign keeps its probability
"""

import sys

import gate_scan
import torch
from g2m import Data
from g2m4 import export, fill, load_plan
from kit import DEV, Scorer, frames
from refine import load_base


def main():
    c, name, cuts = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3:]] or [0.0, 0.2, 0.35, 0.5]
    net, st = load_base(c, name, False)
    S, total, plan = Scorer(c), frames(c), load_plan(c, "plan")
    data = Data(c, st["vocab"], st["signers"])
    for z in cuts:

        def commit(P, d, *a, z=z):
            g, w, gm = fill(P, d, *a)
            own = w[..., 0]
            return g, torch.cat((torch.where(own >= z, gm.float(), own)[..., None], w[..., 1:] * 0), -1), gm

        gate_scan.fill = commit
        X = gate_scan.render(net, data, plan, total, gain=1.0)
        S(f"{name}_commit{z:g}_gain1", [export(x[None].to(DEV), [len(x)], 0.2)[0] for x in X])


if __name__ == "__main__":
    main()
