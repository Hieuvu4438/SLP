"""Diagnosis only: a network that learned with signers is told who really signs the validation clip. How good is it as an estimator when
the largest thing that no sentence tells is known? (CPU or GPU)       usage: true_signer.py <corpus> <run> <sure> <bare|own>"""

import json
import sys

import kit
import numpy as np
from common import load, split
from signer_text import val_signers

from methods.articulator_flow.infer import Generator

c, run, sure, kind = sys.argv[1:]
import torch  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
s = torch.load(f"outputs/caf_improve/ckpt/{c}/{run}.pt", map_location="cpu", weights_only=True)["signers"]
g, va = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", dev), split(c)
plans, free = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"], load(f"{c}_free")
who, out = list(val_signers(c, [x["name"] for x in va.inputs])), [None] * len(va.inputs)
print("signers of the clips:", {k: who.count(k) for k in sorted(set(who))}, "| known to the network:", s, flush=True)
for k in sorted(set(who)):
    ids = [i for i, w in enumerate(who) if w == k]
    g.share = [float(q == k) for q in s]
    known = dict(crowd=1) if k in s else {}
    for i, x in zip(ids, g([va.inputs[i] for i in ids], [plans[i] for i in ids], frames=[len(free[i]) for i in ids], sure=sure if sure[0].isalpha() else float(sure), bare=kind == "bare", **known)):
        out[i] = x
name = f"anchor_{run}_truesigner{'_bare' if kind == 'bare' else ''}_{sure}"
np.savez(f"outputs/caf_improve/pred/{c}_{name}.npz", **{str(i): x for i, x in enumerate(out)})
kit.Scorer(c)(name, out)
