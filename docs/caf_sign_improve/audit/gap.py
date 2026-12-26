"""Where is the draft worse than its sentence allows? Clips that the network has not seen, latents, units of the loss `draft`. (CPU)

train.py --watch leaves out clips with all other clips of their sentences. Their tokens are judged with the true plan, borders and
evidence: the mean motion, the written form of the sign and the draft, next to the variance between the people who sign the sentence
(see floor.py), which no deterministic predictor gets under. By how many training clips have the sign, by evidence and by stream.
usage: gap.py <corpus> <run> [watch=256]
"""

import json
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from floor import at, part, warp

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.model import owners
from methods.articulator_flow.plans import GAP
from methods.articulator_flow.prototypes import bridge
from methods.articulator_flow.train import CORPORA, hold_out

c, run = sys.argv[1:3]
k = dict(a.split("=") for a in sys.argv[3:])
path = f"outputs/caf_improve/ckpt/{c}/{run}.pt"
args = torch.load(path, map_location="cpu", weights_only=True)["args"]
g = Generator(path, "cpu")
net, book = g.net.float(), g.book
d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plan = json.load(open(args["plans"].format(corpus=c)))["train"]
sure = json.load(open(args["evidence"].format(corpus=c)))
Y = [y.float() for y in d["y"]]
mean = torch.cat(Y).mean(0)
out = hold_out(d["texts"], int(k.get("watch", 256)), np.random.default_rng(0)).tolist()
mates = defaultdict(list)
for i in out:
    mates[d["texts"][i]].append(i)
far = set(out)
clips = Counter(w for i, n in enumerate(d["names"]) if i not in far for w in {w for w, *_ in plan[n]})
rows = []
for s in range(0, len(out), 16):
    ids = out[s : s + 16]
    n = torch.tensor([len(Y[i]) for i in ids])
    tm = torch.arange(int(n.max()))[None] < n[:, None]
    q = [plan[d["names"][i]] for i in ids]
    text, mask = g.tok.encode_batch([d["texts"][i] for i in ids], device="cpu")
    lang = torch.full((len(ids),), CORPORA[c][1])
    P = book.batch([[w for w, *_ in p] for p in q], [np.array([z[1:] for z in p]).reshape(-1, 2) for p in q])
    e = torch.full(P["sign"].shape, float("nan"))
    for b, i in enumerate(ids):
        z = sure.get(d["names"][i])
        if z:
            e[b, 1 : len(z) + 1] = torch.tensor([float("nan") if w == GAP else v for (w, *_), v in zip(q[b], z, strict=True)])
    with torch.no_grad():
        R = net.read(text, mask, lang, P["sign"], P["pieces"], P["item"])
        cut = P["cut"] * n[:, None, None]
        anchor = net.anchors(R["state"], cut[..., 0], cut[..., 1], P["item"], tm, e)
        form = net.source(bridge(net.prototypes(P["sign"], P["pieces"], e, lang, cut[..., 0], cut[..., 1], P["item"]), P["sign"], book.index.get(GAP)), cut[..., 0], cut[..., 1], P["item"], tm)
        draft = net.draft(text, mask, lang, tm, anchor, None, form)[1]
    own = owners(cut[..., 0], cut[..., 1], P["item"], tm)[0]
    for b, i in enumerate(ids):
        m, y = len(Y[i]), Y[i]
        others = [j for j in mates[d["texts"][i]] if j != i and len(Y[j]) > 2]
        if not others or m < 3 or not q[b]:
            continue
        people = torch.stack([(at(Y[j], warp(y, Y[j], q[b], plan[d["names"][j]])) - y).square() for j in others]).mean(0) / 2
        E = torch.stack([*((x - y).square() for x in (mean[None], form[b, :m], draft[b, :m])), people])  # [4, m, 128]
        streams = E.unflatten(-1, (4, 32)).mean(-1)
        for t in range(m):
            item = int(own[b, t])
            w = q[b][item - 1][0] if 0 < item <= len(q[b]) else None
            rows.append((w, float(e[b, item]), (E[:, t] * part).mean(-1).tolist(), streams[:, t].tolist()))
E, S = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
num = np.array([-1 if r[0] is None else clips[r[0]] for r in rows])
z = np.array([r[1] for r in rows])
excess = (E[:, 2] - E[:, 3]).sum()
print(f"{c} {run}: {len(rows)} tokens of clips with a second signer; mean motion | form | draft | between people | caught of what can be explained | share of the tokens | of the excess")


def line(name, w):
    if w.sum() > 20:
        a = E[w].mean(0)
        print(f"  {name:34s} {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} | {100 * (a[0] - a[2]) / (a[0] - a[3]):4.0f} % | {100 * w.mean():4.0f} % | {100 * (E[w, 2] - E[w, 3]).sum() / excess:4.0f} %")


line("all", np.ones(len(rows), bool))
line("before the first, after the last", num < 0)
for a, b in ((0, 5), (5, 10), (10, 30), (30, 100), (100, 10**9)):
    line(f"sign with {a}-{b - 1} training clips" if b < 10**9 else f"sign with {a} or more", (num >= a) & (num < b))
for a, b in ((-9, 0), (0, 1), (1, 2), (2, 3), (3, 99)):
    line(f"evidence {a} to {b}", (z >= a) & (z < b))
for s, name in enumerate(("trunk and face", "arms", "left hand", "right hand")):
    a = S[:, :, s].mean(0)
    print(f"  {name:34s} {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} | {100 * (a[0] - a[2]) / (a[0] - a[3]):4.0f} % (unweighted)")
