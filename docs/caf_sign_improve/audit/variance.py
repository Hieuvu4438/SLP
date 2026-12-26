"""How much of a real clip do its signs explain, and how much a few numbers for the whole clip? (CPU, training latents, diagnosis)

Residual variance of every latent stream, share of the total variance, after
  signs      the prototypes of its signs on the true time line, never from the clip itself
  + offset   and one constant vector per clip (posture, signer, camera), corrected for the degrees of freedom it takes
  + size     and one factor per clip on the movement of the prototypes
usage: variance.py <corpus>
"""

import json
import sys

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.model import owners
from methods.articulator_flow.infer import Generator
from methods.articulator_flow.prototypes import Uses, lay_out
from methods.articulator_flow.train import ROOT

c = sys.argv[1]
torch.set_num_threads(10)
train = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"]


own = [f[n] for n in train["names"]]


g = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", device="cpu")
uses = Uses(train["y"], own, g.book, 6)
ids = np.random.default_rng(0).permutation(len(own))[:6000].tolist()
part = dict(trunk=slice(0, 32), arms=slice(32, 64), left=slice(64, 96), right=slice(96, 128))
total = torch.cat([y.float() for y in train["y"]]).var(0)
E = {k: torch.zeros(128) for k in ("signs", "offset", "size", "wrong")}
N, last = 0, None
for b in range(0, len(ids), 64):
    q = ids[b : b + 64]
    y = pad_sequence([train["y"][i].float() for i in q], batch_first=True)
    n = torch.tensor([len(train["y"][i]) for i in q])
    tm = torch.arange(y.shape[1])[None] < n[:, None]
    P = g.book.batch([[z for z, *_ in own[i]] for i in q], [np.array([v[1:] for v in own[i]]).reshape(-1, 2) for i in q], "cpu")
    a, e = (P["cut"] * n[:, None, None]).unbind(-1)
    src = lay_out(uses.without(q, P["sign"]).float(), owners(a, e, P["item"], tm)[0], a, e, tm)
    w = tm.float()[..., None]
    m = lambda z, w=w: (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
    r = (y - src) * w
    E["signs"] += (r**2).sum((0, 1))
    d = m(r)
    # movement is correlated in time: a clip of n tokens holds about n/4 independent ones, so its mean takes 4/n of the variance
    honest = (n / (n - 4).clamp_min(1)).float()[:, None, None]
    E["offset"] += (((r - d) * w) ** 2 * honest).sum((0, 1))
    E["wrong"] += (((r - d.roll(1, 0)) * w) ** 2).sum((0, 1))
    yy, ss = (y - m(y)) * w, (src - m(src)) * w
    for sl in part.values():
        k = (yy[..., sl] * ss[..., sl]).sum((1, 2), keepdim=True) / (ss[..., sl] ** 2).sum((1, 2), keepdim=True).clamp_min(1e-6)
        E["size"][sl] += (((yy[..., sl] - k * ss[..., sl]) ** 2) * honest).sum((0, 1))
    N += int(n.sum())
print(f"{c}: {len(ids)} clips, {N} tokens; share of the variance that is left (1 = nothing explained)")
print(f"{'':28s}" + "".join(f"{k:>8s}" for k in (*part, "all")))
rows = {k: [float((v / N)[sl].sum() / total[sl].sum()) for sl in part.values()] for k, v in E.items()}
for k, label in dict(signs="signs", offset="+ offset of the clip", size="+ offset and size", wrong="+ offset of another clip").items():
    print(f"{label:28s}" + "".join(f"{v:8.2f}" for v in (*rows[k], np.mean(rows[k]))))
cut = [1 - b / a for a, b in zip(rows["signs"], rows["offset"])]
print("the offset takes away of what the signs leave: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in zip(part, cut)) + f"; mean {100 * np.mean(cut):.0f} %")
