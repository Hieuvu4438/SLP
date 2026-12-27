"""Who signs is something that no sentence tells. How far is the draft from clips that were left out of the training (true plan, borders and
evidence, as train.py --watch) when a network that learned with signers is told the true signer, nobody, or draws the mean of the drafts
of all signers; next to networks that never heard of signers. (CPU)

usage: signer_use.py <corpus> <run> ... [clips=256]     loss of the draft as in training; also by stream: trunk and face, arms, left, right hand"""

import json
import sys

import numpy as np
import torch
from floor import part

from methods.articulator_flow.cascade import over_signers
from methods.articulator_flow.infer import Generator
from methods.articulator_flow.plans import GAP, signers
from methods.articulator_flow.prototypes import bridge
from methods.articulator_flow.train import CORPORA, hold_out

c, *runs = [a for a in sys.argv[1:] if "=" not in a]
many = int(dict(a.split("=") for a in sys.argv[1:] if "=" in a).get("clips", 256))
d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
out = hold_out(d["texts"], many, np.random.default_rng(0)).tolist()
torch.set_num_threads(8)


@torch.no_grad()
def measure(run):
    path = f"outputs/caf_improve/ckpt/{c}/{run}.pt"
    s = torch.load(path, map_location="cpu", weights_only=True)
    args, people = s["args"], s.get("signers") or []
    del s
    g = Generator(path, "cpu")
    net, book = g.net.float(), g.book
    plan = json.load(open(args["plans"].format(corpus=c)))["train"]
    sure = json.load(open(args["evidence"].format(corpus=c))) if args["evidence"] != "None" else {}
    ids = [i for i in out if plan[d["names"][i]]]
    who = {}
    if people:
        import yaml
        from pathlib import Path

        said = signers(c, [d["names"][i] for i in ids], yaml.safe_load(Path(CORPORA[c][0]).read_text())["data"]["root"])
        who = {i: people.index(p) + 1 for i, p in zip(ids, said) if p in people}
        ids = [i for i in ids if i in who]
    share = torch.tensor(g.share, dtype=torch.float) / max(1, sum(g.share)) if people else None
    kinds = ["true signer", "nobody", "mean of all"] if people else ["no signers"]
    e, total = {k: torch.zeros(4) for k in kinds}, 0
    for q in range(0, len(ids), 8):
        at = ids[q : q + 8]
        n = torch.tensor([len(d["y"][i]) for i in at])
        tm = torch.arange(int(n.max()))[None] < n[:, None]
        y = torch.nn.utils.rnn.pad_sequence([d["y"][i].float() for i in at], batch_first=True)
        p = [plan[d["names"][i]] for i in at]
        text, mask = g.tok.encode_batch([d["texts"][i] for i in at], device="cpu")
        lang = torch.full((len(at),), CORPORA[c][1])
        P = book.batch([[w for w, *_ in x] for x in p], [np.array([z[1:] for z in x]).reshape(-1, 2) for x in p])
        z = torch.full(P["sign"].shape, float("nan"))
        for b, i in enumerate(at):
            if sure.get(d["names"][i]):
                z[b, 1 : len(p[b]) + 1] = torch.tensor([float("nan") if w == GAP else v for (w, *_), v in zip(p[b], sure[d["names"][i]], strict=True)])

        def draft(by, r=1):
            t, m, l, tk, S, W, I = (x.repeat_interleave(r, 0) for x in (text, mask, lang, tm, P["sign"], P["pieces"], P["item"]))  # noqa: E741
            cut, v = (P["cut"] * n[:, None, None]).repeat_interleave(r, 0), z.repeat_interleave(r, 0)
            R = net.read(t, m, l, S, W, I, who=by)
            form = net.source(bridge(net.prototypes(S, W, v, l, cut[..., 0], cut[..., 1], I), S, book.index.get(GAP)), cut[..., 0], cut[..., 1], I, tk)
            return net.draft(t, m, l, tk, net.anchors(R["state"], cut[..., 0], cut[..., 1], I, tk, v), by, form)[1]

        for k in kinds:
            by = None if k == "no signers" else torch.tensor([who[i] for i in at]) if k == "true signer" else torch.zeros(len(at), dtype=torch.long)
            x = over_signers(draft(torch.arange(1, len(share) + 1).repeat(len(at)), len(share)), share) if k == "mean of all" else draft(by)
            e[k] += (((x - y).square() * part).unflatten(-1, (4, -1)).mean((-1)) * tm[..., None]).sum((0, 1))
        total += int(tm.sum())
    for k in kinds:
        v = e[k] / total
        print(f"{c} {run:24s} {k:12s} {len(ids)} clips  draft {v.mean():.4f}   " + "  ".join(f"{a} {b:.4f}" for a, b in zip(("trunk", "arms", "left", "right"), v)), flush=True)


for r in runs:
    measure(r)
