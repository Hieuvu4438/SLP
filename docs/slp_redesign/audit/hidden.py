"""Signer unknown: the hidden-signer token against the average of all signers, and half of each. (CPU)

usage: hidden.py <corpus> <checkpoint>
"""

import sys

import torch
from g2m import Data
from g2m4 import export, load_plan
from gate_scan import render
from kit import DEV, ROOT, Scorer, frames, save
from refine import load_base
from signer_median import restore


def main(c, name):
    S = Scorer(c)
    net, st = load_base(c, name, False)
    data = Data(c, st["vocab"], st["signers"])
    plan, total = load_plan(c, "plan"), frames(c)
    H = render(net, data, plan, total, sure=True, who=None, raw=True)
    X = [x.float() for x in torch.load(ROOT / "cache" / f"{c}_{name}_persigner.pt")]
    w = torch.tensor([data.d["signer"].count(k) for k in data.signers]).float()
    w = w / w.sum()
    for tag, h in (("hidden", lambda a, b: a), ("half", lambda a, b: (a + b) / 2)):
        for gain in (0.0, 1.0):
            y = [export(restore(h(a, (w[:, None, None] * x).sum(0)), x, w, gain)[None].to(DEV), [len(a)])[0] for a, x in zip(H, X)]
            S(f"{name}_{tag}_g{gain:g}", y)
            save(f"{c}_{name}_{tag}_g{gain:g}", y)


if __name__ == "__main__":
    main(*sys.argv[1:])
