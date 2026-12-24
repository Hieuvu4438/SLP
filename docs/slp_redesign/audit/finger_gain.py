"""Amplitude restoration of the arms only, or of arms and fingers. usage: finger_gain.py <corpus> <checkpoint> [finger gains ...]"""

import sys

from g2m import Data
from g2m4 import export, load_plan
from gate_scan import render
from kit import DEV, Scorer, frames, save
from refine import load_base

if __name__ == "__main__":
    c, name = sys.argv[1:3]
    net, st = load_base(c, name, False)
    S, total, plan = Scorer(c), frames(c), load_plan(c, "plan")
    data = Data(c, st["vocab"], st["signers"])
    for f in [float(v) for v in sys.argv[3:]] or [0.0, 0.5]:
        y = [export(x[None].to(DEV), [len(x)], 0.2)[0] for x in render(net, data, plan, total, sure=True, gain=1.0, fingers=f)]
        S(f"{name}_gain1_fingers{f:g}", y)
        save(f"{c}_{name}_gain1_fingers{f:g}", y)
