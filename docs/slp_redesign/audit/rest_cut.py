"""How often should the arms rest? Thresholds of the two-state model, from one cached rendering. (CPU)

usage: rest_cut.py <corpus> <checkpoint> [--gain 0|1]
"""

import argparse

import numpy as np
import torch
from g2m import Data
from g2m4 import export, load_plan
from gate_scan import render
from kit import DEV, ROOT, Scorer, frames, save
from refine import load_base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--gain", type=float, default=0.0)
    p.add_argument("--cuts", type=float, nargs="+", default=[0.15, 0.2, 0.25, 0.3, 0.4])
    A = p.parse_args()
    f = ROOT / "cache" / f"{A.corpus}_{A.name}_raw{A.gain:g}.pt"
    S = Scorer(A.corpus)
    if f.exists():
        X = torch.load(f)
    else:
        net, st = load_base(A.corpus, A.name, False)
        X = render(net, Data(A.corpus, st["vocab"], st["signers"]), load_plan(A.corpus, "plan"), frames(A.corpus), sure=True, gain=A.gain, raw=True)
        torch.save(X, f)
    for cut in A.cuts:
        y = [export(x[None].to(DEV), [len(x)], cut)[0] for x in X]
        S(f"{A.name}_rest{cut}_gain{A.gain:g}", y, dict(left=float(np.mean([(x[:, 133].sigmoid() > cut).float().mean() for x in X])), right=float(np.mean([(x[:, 134].sigmoid() > cut).float().mean() for x in X]))))
        save(f"{A.corpus}_{A.name}_rest{cut}_gain{A.gain:g}", y)


if __name__ == "__main__":
    main()
