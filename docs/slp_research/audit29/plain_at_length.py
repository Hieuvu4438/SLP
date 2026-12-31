"""A trained network, without signs or with a stored plan, at its own length or at that of another run: a control of the ablation. (CPU, validation, no training)
usage: plain_at_length.py <corpus> <checkpoint> <own:<stretch> | run dir whose lengths are taken> <out dir> [plans.json]"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only

import kit
import numpy as np
import torch

from methods.articulator_flow.infer import Generator

torch.set_num_threads(int(os.environ.get("T", 8)))
c, ckpt, how, out = sys.argv[1:5]
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]
plans = json.load(open(sys.argv[5]))["val"] if len(sys.argv) > 5 else None
assert plans is None or len(plans) == len(names)
g = Generator(ckpt, "cpu", corpus=c)
z = None if how.startswith("own:") else np.load(f"{how}/predictions.npz")
poses = []
for s in range(0, len(names), 32):
    kw = dict(stretch=float(how[4:])) if z is None else dict(frames=[len(z[n]) for n in names[s:s + 32]])
    poses += g(va.inputs[s:s + 32], None if plans is None else plans[s:s + 32], batch=32, sure="signed", calm=True, **kw)
    if s % 320 == 0:
        print(s, flush=True)
os.makedirs(out, exist_ok=True)
np.savez(f"{out}/predictions.npz", **dict(zip(names, poses)))
if z is not None:
    assert all(len(p) == len(z[n]) for n, p in zip(names, poses))
print("done", len(poses))
