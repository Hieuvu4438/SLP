"""How strongly should the spoken order hold the learned one back? Readers of round 1, then a scan of the prior. (GPU)

Glosses only print the agreement. The gloss-free criterion is the held-out CTC loss: how well readers that have not seen
a clip explain it with its words in the given order.
usage: order_scan.py <corpus> [folds=3] [epochs=16] [least=5]
"""

import collections
import sys

import numpy as np
import torch
from content import content
from kit import DEV, ROOT, pack
from order import BINS, concordant, look
from torch.nn import functional as F
from word_align import features

from methods.plan_render_refine.signs import collate, train_reader


@torch.no_grad()
def heldout(nets, ft, fold, lab):
    """mean CTC loss per clip, every clip judged by the reader that has not seen it"""
    out = np.zeros(len(ft))
    for k, net in enumerate(nets):
        ids = [i for i in range(len(ft)) if fold[i] == k and lab[i]]
        for s in range(0, len(ids), 64):
            part = ids[s : s + 64]
            lp, n = net(*collate([ft[i] for i in part]))
            y = [torch.tensor(lab[i]) for i in part]
            z = F.ctc_loss(lp.transpose(0, 1), torch.cat(y).to(DEV), n.cpu(), torch.tensor([len(q) for q in y]), reduction="none", zero_infinity=True)
            out[part] = z.cpu().numpy()
    return out[out > 0].mean()


def main(c, folds=3, epochs=16, least=5):
    d = pack(c)
    W = [content(c, t) for t in d["texts"]]
    gloss = [[(content(c, g.lower().replace("-", " ")) or ["?"])[0] if c == "phoenix" else g for g in q] for q in d["gloss"]] if any(d["gloss"]) else None
    n = collections.Counter(w for s in W for w in s)
    words = sorted(w for w, k in n.items() if k >= least)
    ix_ = {w: k + 1 for k, w in enumerate(words)}
    lab = [[ix_.get(w, len(words) + 1) for w in s] for s in W]
    ft = features(c, "train", d)
    key, ix = np.unique(d["texts"], return_inverse=True)
    fold = np.random.default_rng(0).permutation(len(key))[ix] % folds
    nets, seen, peak = [], {}, []
    for k in range(folds):
        nets.append(train_reader(ft, [q if fold[i] != k else [] for i, q in enumerate(lab)], len(words) + 1, epochs=epochs, log=lambda s: None))
        a, b = look(nets[-1], ft, [i for i in range(len(ft)) if fold[i] == k], lab)
        seen.update(a)
        peak += b
    # best log-probability of every word in every clip, by a reader that has not seen the clip: input of synonyms.py
    torch.save(dict(clips=[i for i, _ in peak], words=words, peak=torch.stack([p for _, p in peak])), ROOT / "cache" / f"{c}_peaks.pt")
    total, clip = {}, {}
    for i, s in seen.items():
        total[ix[i]], clip[ix[i]] = total.get(ix[i], 0) + s, i
    t = (np.arange(BINS) + 0.5) / BINS
    print(c, "clips", len(W), "sentences", len(key), "| spoken order: held-out loss %.3f" % heldout(nets, ft, fold, lab), "| agrees with the gloss %.1f%% of %d" % concordant(W, gloss) if gloss else "", flush=True)
    for width in (0.1, 0.15, 0.2, 0.3, 0.5):
        new = {}
        for q, s in total.items():
            i = clip[q]
            b = (np.arange(len(W[i])) + 0.5) / len(W[i])
            z = np.where(np.array(lab[i]) > len(words), b, t[(s - (t[None] - b[:, None]) ** 2 / (2 * width**2)).argmax(1)])
            new[q] = np.lexsort((b, z))
        o = [[W[i][k] for k in new[ix[i]]] if ix[i] in new else [] for i in range(len(W))]
        l2 = [[lab[i][k] for k in new[ix[i]]] if ix[i] in new else [] for i in range(len(W))]
        moved = np.mean([a != b for a, b in zip(o, W)])
        print(f"  prior width {width}: held-out loss {heldout(nets, ft, fold, l2):.3f} | clips with a new order {moved:.2f}", "| agrees with the gloss %.1f%%" % concordant(o, gloss)[0] if gloss else "", flush=True)


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], **{q: int(v) for q, v in k.items()})
