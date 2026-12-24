"""Frames of the content words in the training clips, without gloss: a CTC reader from real motion to the words of the
sentence, trained on all training clips, then forced alignment. Same code as the sign alignment of the method. (GPU)

usage: word_align.py <corpus> [epochs=30] [least=5] [out=words]      writes cache/<corpus>_<out>.pt
"""

import collections
import sys

import numpy as np
import torch
from content import content
from h2s_reader import recall
from kit import DEV, ROOT, pack

from methods.plan_render_refine.signs import align, collate, reader_features, train_reader


def features(c, name, d):
    f = ROOT / "cache" / f"{c}_reader_feats{'' if name == 'train' else '_val'}.pt"
    if f.exists():
        return torch.load(f, map_location=DEV)
    x = torch.cat([reader_features(d["body"][s : s + 65536].to(DEV).float(), d["hands"][s : s + 65536].to(DEV).float()) for s in range(0, len(d["body"]), 65536)])
    return [x[a:b].half() for a, b in zip(d["off"][:-1], d["off"][1:])]


def main(c, epochs=30, least=5, out="words"):
    d, v = pack(c), pack(c, "val")
    W, V = [content(c, t) for t in d["texts"]], [content(c, t) for t in v["texts"]]
    n = collections.Counter(w for s in W for w in s)
    vocab = sorted(w for w, k in n.items() if k >= least)
    ix = {w: k + 1 for k, w in enumerate(vocab)}
    lab = [[ix[w] for w in s if w in ix] for s in W]
    ft, fv = features(c, "train", d), features(c, "val", v)
    net = train_reader(ft, lab, len(vocab), epochs=epochs, log=lambda s: print(s, flush=True))

    @torch.no_grad()
    def read(fs):
        h = []
        for s in range(0, len(fs), 32):
            lp, m = net(*collate(fs[s : s + 32]))
            for p, k in zip(lp.argmax(-1).cpu().numpy(), m.tolist()):
                h.append([int(a) for q, a in enumerate(p[:k]) if a and (q == 0 or a != p[q - 1])])
        return h

    h, ref = read(fv), [[ix.get(w, -1) for w in s] for s in V]
    show = lambda r: {k: round(q, 1) for k, q in r.items()}  # noqa: E731
    print("vocabulary", len(vocab), "| val real motion", show(recall(h, ref)), "| words of another sentence", show(recall(h, ref[1:] + ref[:1])))
    w = align(net, ft, lab)
    new = [[(vocab[g - 1], a, b) for g, a, b in q] for q in w]
    size = np.array([b - a for q in new for _, a, b in q])
    print("aligned clips", sum(map(bool, new)), "of", len(new), "| frames per word", np.percentile(size, [5, 25, 50, 75, 95]))
    torch.save(new, ROOT / "cache" / f"{c}_{out}.pt")


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], **{q: (v if q == "out" else int(v)) for q, v in k.items()})
