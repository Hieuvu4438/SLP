"""How2Sign: CTC readers from real motion to content words, trained on disjoint halves of the training videos.

Chance level: the words of another sentence. Real validation motion reaches only 6 % recall (chance 1.3 %), far too
little for a transcript; forced alignment of the known words (word_align.py, order.py) still finds usable windows.
usage: h2s_reader.py [--epochs N | --stored NAME ...]
"""

import collections
import re
import sys
from pathlib import Path

import numpy as np
import torch
from h2s_words import words
from kit import DEV, ROOT, fk_model, pack
from recog import Reader, align, batched, collate, decode
from torch import nn
from torch.nn import functional as F

WIDTH = 512


def recall(hyp, ref):
    n = max(1, sum(map(len, ref)))
    ordered = sum(len(align(h, r)[1]) for h, r in zip(hyp, ref))
    bag = sum(sum((collections.Counter(h) & collections.Counter(r)).values()) for h, r in zip(hyp, ref))
    return dict(recall=100 * ordered / n, bag=100 * bag / n, precision=100 * bag / max(1, sum(map(len, hyp))), ratio=sum(map(len, hyp)) / n)


def fit(tag, ids, ft, lab, vocab, val, vlab, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net, bs = Reader(81, len(vocab), WIDTH).to(DEV), 48
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(ids) // bs), pct_start=0.15)
    size, best = np.array([len(ft[i]) for i in ids]), (-1, None)
    for ep in range(epochs):
        net.train()
        o = np.argsort(size + rng.uniform(-15, 15, len(size)))
        B = [o[s : s + bs] for s in range(0, len(o) - bs + 1, bs)]
        tot = 0.0
        for b in [B[k] for k in rng.permutation(len(B))]:
            q = [ids[k] for k in b]
            x, v = collate([ft[i] for i in q], rng)
            lp, n = net(x, v)
            y = [torch.tensor(lab[i]) for i in q]
            loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(y).to(DEV), n.cpu(), torch.tensor([len(k) for k in y]), zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            tot += float(loss.detach())
        if ep % 4 == 3 or ep == epochs - 1:
            r = recall(decode(net, val), vlab)
            print(tag, ep, "loss %.3f" % (tot / len(B)), {k: round(q, 2) for k, q in r.items()}, flush=True)
            if r["recall"] > best[0]:
                best = (r["recall"], {k: q.detach().cpu().clone() for k, q in net.state_dict().items()})
    net.load_state_dict(best[1])
    torch.save(dict(state=best[1], vocab=vocab, width=WIDTH), Path("outputs/caf_diag15") / f"how2sign_word{tag}.pt")
    return net.eval()


def main(epochs=24):
    tr, va, fk = pack("how2sign", "train"), pack("how2sign", "val"), fk_model()

    def feats(d, f):
        if f.exists():
            return torch.load(f)
        q = batched(fk, [d["X"][a:b].numpy() for a, b in zip(d["off"][:-1], d["off"][1:])])
        torch.save(q, f)
        return q

    ft, fv = feats(tr, ROOT / "cache/how2sign_reader_feats.pt"), feats(va, ROOT / "cache/how2sign_reader_feats_val.pt")
    print("features", len(ft), len(fv), flush=True)
    W, Wv = [words(t) for t in tr["texts"]], [words(t) for t in va["texts"]]
    c = collections.Counter(w for s in W for w in s)
    vocab = ["<blank>"] + sorted(w for w, k in c.items() if k >= 10)
    ix = {w: k for k, w in enumerate(vocab)}
    lab, vlab = [[ix[w] for w in s if w in ix] for s in W], [[ix.get(w, -1) for w in s] for s in Wv]
    video = [re.sub(r"_\d+-\d+-rgb.*|-\d+-rgb.*", "", n) for n in tr["names"]]  # halves are disjoint in videos
    half = {v: k % 2 for k, v in enumerate(np.random.default_rng(1).permutation(sorted(set(video))))}
    use = [i for i in range(len(ft)) if lab[i] and len(ft[i]) // 4 > 2 * len(lab[i])]
    print("vocab", len(vocab), "usable clips", len(use), "videos", len(half), flush=True)
    A, B = [i for i in use if half[video[i]] == 0], [i for i in use if half[video[i]] == 1]
    shuffled = vlab[1:] + vlab[:1]
    nets = {}
    for tag, ids, seed in (("reader", A, 0), ("judge", B, 1)):
        nets[tag] = fit(tag, ids, ft, lab, vocab, fv, vlab, epochs, seed)
        h = decode(nets[tag], fv)
        print(tag, "val real motion", {k: round(q, 2) for k, q in recall(h, vlab).items()}, "| other sentence", {k: round(q, 2) for k, q in recall(h, shuffled).items()}, flush=True)
        per = collections.Counter()
        tot = collections.Counter(w for s in vlab for w in s)
        for p, r in zip(h, vlab):
            for k in align(p, r)[1]:
                per[r[k]] += 1
        print("best read words", [(vocab[w], per[w], tot[w]) for w, _ in per.most_common(40)], flush=True)


def stored():
    """word recall of the systems whose How2Sign validation output is stored (motion read by both readers)"""
    from kit import split
    from parts import outputs

    va, fk, sp = pack("how2sign", "val"), fk_model(), split("how2sign")
    ref = [words(t) for t in va["texts"]]
    nets = {}
    for tag in ("wordreader", "wordjudge"):
        d = torch.load(Path("outputs/caf_diag15") / f"how2sign_{tag}.pt", weights_only=False, map_location=DEV)
        nets[tag] = Reader(81, len(d["vocab"]), d["width"]).to(DEV).eval(), {w: k for k, w in enumerate(d["vocab"])}
        nets[tag][0].load_state_dict(d["state"])
    for name in sys.argv[sys.argv.index("--stored") + 1 :]:
        z = outputs("how2sign", name, sp)
        ft = batched(fk, [np.asarray(z[i], np.float32) for i in range(len(sp.inputs))])
        for tag, (net, ix) in nets.items():
            lab = [[ix.get(w, -1) for w in s] for s in ref]
            h = decode(net, ft)
            print(f"{name:14s} {tag:10s}", {k: round(v, 2) for k, v in recall(h, lab).items()}, "| other sentence", round(recall(h, lab[1:] + lab[:1])["recall"], 2), flush=True)


if __name__ == "__main__":
    stored() if "--stored" in sys.argv else main(int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 24)
