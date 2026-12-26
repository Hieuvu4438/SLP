"""DTW-JPE of every system at any clip length and any size of movement. (CPU, validation)

DTW-JPE falls when a clip gets shorter and when its movements get smaller, so two systems may only be compared at equal length and
equal size. Every output is played faster or slower and drawn away from or towards its own mean pose by fixed factors, the same
ones for all systems, and scored again.
usage: fair.py <corpus> <clips or 0> <output> ...   (names as in parts.outputs)   -> lines in outputs/caf_improve/fair.jsonl
Lines that are already there are not computed again."""

import json
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from common import split
from parts import outputs

SIZES, LENGTHS = (0.8, 0.9, 1.0, 1.1, 1.25, 1.5), (0.65, 0.8, 0.9, 1.0, 1.1)
c, many, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
torch.set_num_threads(4)
va, fk, F = split(c), kit.fk_model(), Path("outputs/caf_improve/fair.jsonl")
done = {(r["corpus"], r["clips"], r["name"], r["size_by"], r["length_by"]) for r in map(json.loads, F.read_text().splitlines())} if F.exists() else set()


def drawn(x, size, length):
    """the clip with its movements `size` times as large around its mean pose, `length` times as long"""
    x = np.asarray(x, np.float32)
    x = x.mean(0) + size * (x - x.mean(0))
    t = np.linspace(0, len(x) - 1, max(2, round(length * len(x))))
    a = np.floor(t).astype(int).clip(0, len(x) - 2)
    return x[a] + (t - a)[:, None].astype(np.float32) * (x[a + 1] - x[a])


def spread(x):
    j, _ = kit.joints(fk, torch.from_numpy(x).to(kit.DEV))
    w = (j[:, 5:7] - j[:, :1]).cpu().numpy()
    return np.sqrt(((w - w.mean(0)) ** 2).sum(-1).mean(0))


for name in names:
    z = outputs(c, name, va)
    ids = sorted(z)
    if many:
        ids = sorted(np.random.default_rng(0).permutation(ids)[:many].tolist())
    real, wide = [np.asarray(va.targets[i], np.float32) for i in ids], None
    for s, l in [(s, 1.0) for s in SIZES] + [(1.0, l) for l in LENGTHS if l != 1.0]:
        if (c, len(ids), name, s, l) in done:
            continue
        with torch.no_grad():
            wide = wide if wide is not None else np.array([spread(x) for x in real])
            p = [drawn(z[i], s, l) for i in ids]
            body, hand = kit.dtw(fk, p, real)
            own = np.array([spread(x) for x in p]) / np.maximum(wide, 1e-4)
        r = dict(corpus=c, clips=len(ids), name=name, size_by=s, length_by=l, left=float(np.median(own[:, 0])), right=float(np.median(own[:, 1])),
                 length=sum(map(len, p)) / sum(map(len, real)), body=float(np.mean(body)), hand=float(np.mean(hand)))
        with F.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
