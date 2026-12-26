"""How well every moment of a clip suits every word of its sentence, by two networks: order-free grounding and the CTC reader. (GPU)

usage: curves.py <corpus> <tag>        writes outputs/caf_improve/ground/<corpus>_<tag>_curves.pt for link.py and core_plans.py
The CTC word reader exists for How2Sign only; elsewhere its curves are empty (nan).
"""

import json
import sys

import numpy as np
import torch
from ground import OUT, Ground
from kit import DEV, ROOT, fk_model, split
from recog import Reader, batched, collate

c, tag = sys.argv[1:3]
d = json.loads((OUT / f"{c}_{tag}.json").read_text())
st = torch.load(OUT / f"{c}_{tag}.pt", map_location=DEV)
know = {w: k for k, w in enumerate(st["words"])}
net = Ground(st["state"]["vec"]).to(DEV).eval()
net.load_state_dict(st["state"])
rd = torch.load(ROOT / "cache/how2sign_wordreader.pt", weights_only=False, map_location=DEV)
old = Reader(81, len(rd["vocab"]), rd["width"]).to(DEV).eval()
old.load_state_dict(rd["state"])
ix, fk = {w: k for k, w in enumerate(rd["vocab"])} if c == "how2sign" else {}, fk_model()
tr, va = split(c, "train"), split(c, "val")
number = {tr.inputs[k]["name"]: k for k in range(len(tr.inputs))}


@torch.no_grad()
def curves(motion, asked):
    out = [[] for _ in asked]
    for s in range(0, len(motion), 64):
        ft = batched(fk, [np.asarray(x, np.float32) for x in motion[s : s + 64]])
        x, v = collate(ft)
        (h, m), (lp, _n) = net.motion(x, v), old(x, v)
        for q in range(len(ft)):
            T = int(m[q].sum())
            for o, lists in zip(out, asked):
                g = lists[s + q]
                a = net.word(torch.tensor([know[w] for w in g], device=DEV)) @ h[q, :T].T if g else torch.zeros(0, T)
                p = lp[q, :T].float()
                b = torch.stack([p[:, ix[w]] if w in ix else torch.full((T,), float("nan"), device=DEV) for w in g]) if g else torch.zeros(0, T)
                o.append((g, len(ft[q]), a.half().cpu().numpy(), b.half().cpu().numpy()))
    return out


names = list(d["train"])
said = lambda q: [w for w, _, _ in q]  # noqa: E731
r = dict(names=names, train=curves([tr.targets[number[a]] for a in names], [[said(d["train"][a]) for a in names]])[0])
r["own"], r["other"] = curves([va.targets[i] for i in range(len(va.inputs))], [[said(q) for q in d[k]] for k in ("own", "other")])
torch.save(r, OUT / f"{c}_{tag}_curves.pt")
print("done", len(names))
