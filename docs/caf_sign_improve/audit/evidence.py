"""How sure is it that a word of the sentence is signed in the clip? (GPU)

z = (peak of the word in its clip - mean peak of that word in clips without it) / its spread there, order-free network of ground.py.
usage: evidence.py <corpus> <tag> [clips=1500]      writes outputs/caf_improve/ground/<corpus>_<tag>_null.npz (words, mean, spread)
"""

import json
import sys

import numpy as np
import torch
from ground import OUT, Ground
from kit import DEV, fk_model, split
from recog import batched, collate
from torch.nn import functional as F

c, tag = sys.argv[1:3]
clips = dict(a.split("=") for a in sys.argv[3:]).get("clips", 1500)
st = torch.load(OUT / f"{c}_{tag}.pt", map_location=DEV)
net = Ground(st["state"]["vec"]).to(DEV).eval()
net.load_state_dict(st["state"])
d, tr = json.loads((OUT / f"{c}_{tag}.json").read_text())["train"], split(c, "train")
info = {tr.inputs[i]["name"]: i for i in range(len(tr.inputs))}
names = [list(d)[k] for k in np.random.default_rng(0).choice(len(d), int(clips), replace=False)]
know, fk = {w: k for k, w in enumerate(st["words"])}, fk_model()
P = torch.zeros(len(names), len(know))
with torch.no_grad():
    q = net.word(torch.arange(len(know), device=DEV))
    for s in range(0, len(names), 64):
        ft = batched(fk, [np.asarray(tr.targets[info[a]], np.float32) for a in names[s : s + 64]])
        h, m = net.motion(*collate(ft))
        for k in range(len(ft)):
            x = q @ h[k, m[k]].T
            P[s + k] = F.avg_pool1d(x[None], 3, 1, 1, count_include_pad=False)[0].amax(1).cpu()
has = torch.zeros_like(P, dtype=torch.bool)
for r, a in enumerate(names):
    has[r, [know[w] for w, _, _ in d[a]]] = True
w = (~has).float()
mean = (P * w).sum(0) / w.sum(0)
sd = (((P - mean) ** 2 * w).sum(0) / w.sum(0)).sqrt()
np.savez(OUT / f"{c}_{tag}_null.npz", words=np.array(st["words"]), mean=mean.numpy(), sd=sd.numpy())
print("done", mean.mean().item(), sd.mean().item())
