"""Clip lengths that a network gives by itself, against the real ones. (CPU, no motion is made)   usage: lengths.py <corpus> <run>"""
import json
import sys

import numpy as np
import torch
from common import load, split

from methods.articulator_flow.data import CORPORA
from methods.articulator_flow.infer import Generator

c, run = sys.argv[1:3]
va, plans = split(c, "val"), json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
g, n = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", "cpu"), []
for s in range(0, len(plans), 64):
    ids = range(s, min(s + 64, len(plans)))
    text, mask = g.tok.encode_batch([va.inputs[i]["text"] for i in ids], device="cpu")
    P = g.book.batch([plans[i] for i in ids])
    with torch.no_grad():
        n += (4 * g.net.read(text, mask, torch.full((len(ids),), CORPORA[c][1]), P["sign"], P["pieces"], P["item"])["units"].round().clamp(10, 100)).tolist()
real = np.array([len(x) for x in va.targets])
r = np.array(n) / real
print(f"{c} {run}: total length / real {sum(n) / real.sum():.3f}, mean of the ratios {r.mean():.3f}, median {np.median(r):.3f}")
