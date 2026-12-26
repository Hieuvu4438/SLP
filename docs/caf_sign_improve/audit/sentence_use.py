"""What does the network take from the sentence, once it knows the plan? Loss of the form and the draft with the true plan, borders and
evidence, while the sentence is the true one, none, or one of another clip; on training clips and on clips left out (train.py --watch). (CPU)

A sentence that matters on seen clips only is memory: the network recognises it and draws what it has seen.
usage: sentence_use.py <corpus> <run> [clips=256]
"""

import json
import sys

import numpy as np
import torch
from floor import part

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.plans import GAP
from methods.articulator_flow.prototypes import bridge
from methods.articulator_flow.train import CORPORA, hold_out

c, run = sys.argv[1:3]
many = int(dict(a.split("=") for a in sys.argv[3:]).get("clips", 256))
path = f"outputs/caf_improve/ckpt/{c}/{run}.pt"
args = torch.load(path, map_location="cpu", weights_only=True)["args"]
g = Generator(path, "cpu")
net, book = g.net.float(), g.book
d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plan = json.load(open(args["plans"].format(corpus=c)))["train"]
sure = json.load(open(args["evidence"].format(corpus=c))) if args["evidence"] != "None" else {}
out = hold_out(d["texts"], 256, np.random.default_rng(0)).tolist()
rng, far = np.random.default_rng(1), set(out)
seen = [int(i) for i in rng.permutation(len(d["y"])) if int(i) not in far and plan[d["names"][i]]][:many]
out = [i for i in out if plan[d["names"][i]]][:many]


@torch.no_grad()
def loss(ids, texts):
    e = np.zeros(3)
    for s in range(0, len(ids), 16):
        at, said = ids[s : s + 16], texts[s : s + 16]
        n = torch.tensor([len(d["y"][i]) for i in at])
        tm = torch.arange(int(n.max()))[None] < n[:, None]
        y = torch.nn.utils.rnn.pad_sequence([d["y"][i].float() for i in at], batch_first=True)
        q = [plan[d["names"][i]] for i in at]
        text, mask = g.tok.encode_batch(said, device="cpu")
        lang = torch.full((len(at),), CORPORA[c][1])
        P = book.batch([[w for w, *_ in p] for p in q], [np.array([z[1:] for z in p]).reshape(-1, 2) for p in q])
        z = torch.full(P["sign"].shape, float("nan"))
        for b, i in enumerate(at):
            if sure.get(d["names"][i]):
                z[b, 1 : len(q[b]) + 1] = torch.tensor([float("nan") if w == GAP else v for (w, *_), v in zip(q[b], sure[d["names"][i]], strict=True)])
        R = net.read(text, mask, lang, P["sign"], P["pieces"], P["item"])
        cut = P["cut"] * n[:, None, None]
        anchor = net.anchors(R["state"], cut[..., 0], cut[..., 1], P["item"], tm, z)
        proto = net.prototypes(P["sign"], P["pieces"], z, lang, cut[..., 0], cut[..., 1], P["item"])
        form = net.source(bridge(proto, P["sign"], book.index.get(GAP)), cut[..., 0], cut[..., 1], P["item"], tm)
        draft = net.draft(text, mask, lang, tm, anchor, None, form)[1]
        for k, x in enumerate((form, draft)):
            e[k] += float((((x - y).square() * part).mean(-1) * tm).sum())
        e[2] += int(tm.sum())
    return e[0] / e[2], e[1] / e[2]


for name, ids in (("clips it learned from", seen), ("clips it has not seen", out)):
    own = [d["texts"][i] for i in ids]
    turn = [own[k] for k in rng.permutation(len(own))]
    r = {k: loss(ids, v) for k, v in {"its sentence": own, "another sentence": turn, "no sentence": ["." for _ in own]}.items()}
    print(f"{c} {run}, {len(ids)} {name}: form {r['its sentence'][0]:.3f} | draft with " + ", ".join(f"{k} {v[1]:.3f}" for k, v in r.items()), flush=True)
