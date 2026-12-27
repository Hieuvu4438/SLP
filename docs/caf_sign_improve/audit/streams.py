"""Which part of the body has to sign clearly? The estimate is made twice, for signs as clear as usual and as clear as where they are
signed; every stream of the latent (trunk + head, arms + wrists, left hand, right hand) is then taken from one of the two. (CPU)

usage: streams.py <corpus> <run> <who is clear> ...     who: letters of t(runk), a(rms), h(ands), or a share for all three, "0,0.5,1"
"""

import json
import sys

import kit
import numpy as np
import torch
from common import load, split
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.infer import Generator

c, run, *ways = sys.argv[1:]
va, free = split(c), load(f"{c}_free")
frames = [len(free[i]) for i in range(len(va.inputs))]
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", "cpu")
plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
usual, clear = (g(va.inputs, plans, frames=frames, sure=z, latents=True) for z in ("usual", "signed"))
S = kit.Scorer(c)
for way in ways:
    share = [float(q) for q in way.split(",")] if "," in way else [float(q in way) for q in "tah"]
    w = torch.tensor([share[0]] * 32 + [share[1]] * 32 + [share[2]] * 64)
    y, out = [torch.lerp(a, b, w) for a, b in zip(usual, clear, strict=True)], []
    with torch.no_grad():
        for s in range(0, len(y), 32):
            q = pad_sequence(y[s : s + 32], batch_first=True)
            tm = pad_sequence([torch.ones(len(v), dtype=torch.bool) for v in y[s : s + 32]], batch_first=True)
            x = g.codec.decode(g.scale.inverse(q, tm), tm, g.fk).pose_133.float()
            out += [v[: 4 * len(u)].numpy() for v, u in zip(x, y[s : s + 32])]
    name = f"anchor_{run}_clear-{way}"
    S(name, out)
    np.savez(f"outputs/caf_improve/pred/{c}_{name}.npz", **{str(i): v for i, v in enumerate(out)})
