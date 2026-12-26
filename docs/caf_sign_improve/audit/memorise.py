"""Does the network know the training sentences by heart? The length of a clip says so: it depends on the signer, not on the text.

Error of the predicted clip length on training sentences and on validation sentences, for every checkpoint, against always
saying the same number of tokens per word (fitted on the training sentences).   usage: memorise.py <corpus> <run> ...   (CPU)
"""

import json
import sys

import numpy as np
import torch
from common import load, split

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.train import CORPORA, ROOT

c, runs = sys.argv[1], sys.argv[2:]
va, f = split(c), json.load(open(f"outputs/caf_improve/plans/{c}.json"))
tr = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
pick = np.random.default_rng(0).permutation(len(tr["names"]))[: min(800, len(va.inputs))]
text = {"train": [tr["texts"][i] for i in pick], "val": [q["text"] for q in va.inputs]}
plan = {"train": [[g for g, *_ in f["train"][tr["names"][i]]] for i in pick], "val": f["val"]}
true = {"train": np.array([len(tr["y"][i]) for i in pick]), "val": np.array([len(p) / 4 for p in va.targets])}
error = lambda p, q: np.abs(np.log(p / q)).mean()
size = lambda s: np.array([[len(q), 1.0] for q in plan[s]])
w = np.linalg.lstsq(size("train"), true["train"], rcond=None)[0]
print(f"{c} {'plan length only':18s} train {error(size('train') @ w, true['train']):.3f}  val {error(size('val') @ w, true['val']):.3f}", flush=True)
for r in runs:
    g, e = Generator(f"outputs/caf_improve/ckpt/{c}/{r}.pt", "cpu"), {}
    for s in text:
        p = []
        for i in range(0, len(text[s]), 32):
            t, m = g.tok.encode_batch(text[s][i : i + 32], device=g.dev)
            P = g.book.batch(plan[s][i : i + 32], None, g.dev) if g.planned else {}
            with torch.no_grad():
                p += g.net.read(t, m, torch.full((len(t),), CORPORA[c][1]), *(P[z] for z in ("sign", "pieces", "item") if g.planned), who=torch.zeros(len(t), dtype=torch.long) if g.share else None)["units"].float().tolist()
        e[s] = error(np.array(p), true[s])
    print(f"{c} {r:18s} train {e['train']:.3f}  val {e['val']:.3f}", flush=True)
