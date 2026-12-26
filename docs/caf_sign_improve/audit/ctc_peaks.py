"""The windows of the CTC word reader in the form of ground.py: same words, same 16 frames, so that only the way of linking differs. (GPU)

forced = middle of the forced alignment, which keeps the order of the sentence; peak = where the reader sees the word best, no order.
usage: ctc_peaks.py <file of ground.py, how2sign>        writes how2sign_{forced,peak,free_same}.json next to it
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from ground import HALF
from kit import DEV, ROOT, fk_model, split
from recog import Reader, batched, collate

from methods.chereme_anchor_flow.ses.reader import ctc_windows

src = Path(sys.argv[1])
d = json.loads(src.read_text())
rd = torch.load(ROOT / "cache/how2sign_wordreader.pt", weights_only=False, map_location=DEV)
net = Reader(81, len(rd["vocab"]), rd["width"]).to(DEV).eval()
net.load_state_dict(rd["state"])
ix, fk = {w: k for k, w in enumerate(rd["vocab"])}, fk_model()
tr, va = split("how2sign", "train"), split("how2sign", "val")
number = {tr.inputs[k]["name"]: k for k in range(len(tr.inputs))}


@torch.no_grad()
def windows(motion, asked):
    """asked: lists of word lists per clip; -> for each list the forced and the peak windows"""
    out = [[] for _ in asked]
    for s in range(0, len(motion), 64):
        ft = batched(fk, [np.asarray(x, np.float32) for x in motion[s : s + 64]])
        lp, n = net(*collate(ft))
        for q in range(len(ft)):
            p, T = lp[q, : int(n[q])].float().cpu().numpy(), len(ft[q])
            for o, lists in zip(out, asked):
                g = [w for w in lists[s + q] if w in ix]
                box = lambda m: (lambda a: [a, min(T, a + 2 * HALF)])(min(max(0, round(m) - HALF), max(0, T - 2 * HALF)))  # noqa: E731
                w = ctc_windows(p, [ix[k] for k in g], T) if g and len(p) > len(g) else None
                o.append(([[k, *box((a + e) / 2)] for k, (a, e) in zip(g, w or [])], [[k, *box((int(p[:, ix[k]].argmax()) + 0.5) * 4)] for k in g]))
    return out


names = list(d["train"])
T = windows([tr.targets[number[a]] for a in names], [[[g for g, _, _ in d["train"][a]] for a in names]])[0]
V = windows([va.targets[i] for i in range(len(va.inputs))], [[[g for g, _, _ in q] for q in d[k]] for k in ("own", "other")])
for j, tag in enumerate(("forced", "peak")):
    r = dict(train={a: q[j] for a, q in zip(names, T)}, own=[q[j] for q in V[0]], other=[q[j] for q in V[1]])
    src.with_name(f"how2sign_{tag}.json").write_text(json.dumps(r))
keep = lambda q: [w for w in q if w[0] in ix]  # noqa: E731
src.with_name("how2sign_free_same.json").write_text(json.dumps(dict(train={a: keep(q) for a, q in d["train"].items()}, own=[keep(q) for q in d["own"]], other=[keep(q) for q in d["other"]])))
print("done", len(names))
