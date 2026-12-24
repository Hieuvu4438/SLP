"""Second gloss reader, used only to score arms: other seed and width than the reader that places CSL windows."""

import sys

import numpy as np
import torch
from common import OUT, split
from recog import Reader, batched, collate, decode, rates

from methods.chereme_anchor_flow.geometry import KinemaSMPLX


def main(c, seed=1, width=512):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = split(c, "train"), split(c)
    fk = KinemaSMPLX().cuda().eval()
    ft = batched(fk, [tr.targets[i] for i in range(len(tr.inputs))])
    vocab = ["<blank>"] + sorted({g for x in tr.inputs for g in x["gloss"].split()})
    ix = {g: i for i, g in enumerate(vocab)}
    lab = [[ix[g] for g in x["gloss"].split()] for x in tr.inputs]
    texts = sorted({x["text"] for x in tr.inputs})
    hold = set(np.array(texts, dtype=object)[rng.permutation(len(texts))[: len(texts) // 20]])
    fit = [i for i, x in enumerate(tr.inputs) if x["text"] not in hold and lab[i]]
    dev = [i for i, x in enumerate(tr.inputs) if x["text"] in hold]
    net = Reader(81, len(vocab), width).cuda()
    epochs, bs = 40, 32
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(fit) // bs), pct_start=0.15)
    size, best = np.array([len(ft[i]) for i in fit]), (1e9, None)
    for ep in range(epochs):
        net.train()
        order = np.argsort(size + rng.uniform(-15, 15, len(size)))
        batches = [order[s : s + bs] for s in range(0, len(order) - bs + 1, bs)]
        for b in [batches[k] for k in rng.permutation(len(batches))]:
            ids = [fit[k] for k in b]
            lp, n = net(*collate([ft[i] for i in ids], rng))
            y = [torch.tensor(lab[i]) for i in ids]
            loss = torch.nn.functional.ctc_loss(lp.transpose(0, 1), torch.cat(y).cuda(), n.cpu(), torch.tensor([len(k) for k in y]), zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
        if ep % 4 == 3:
            r = rates(decode(net, [ft[i] for i in dev]), [lab[i] for i in dev])
            print(ep, {k: round(float(q), 2) for k, q in r.items()}, flush=True)
            if r["wer"] < best[0]:
                best = (r["wer"], {k: q.detach().cpu().clone() for k, q in net.state_dict().items()})
    torch.save(dict(state=best[1], vocab=vocab, width=width), OUT / f"{c}_judge.pt")
    net.load_state_dict(best[1])
    ref = [[ix.get(g, -1) for g in x["gloss"].split()] for x in va.inputs]
    print("val GT", rates(decode(net, batched(fk, [va.targets[i] for i in range(len(ref))])), ref))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
