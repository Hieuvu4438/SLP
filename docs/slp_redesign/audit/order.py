"""Which content words are signed, and in which order: learned from motion and sentences alone, without gloss. (GPU)

The spoken order is not the signed order, and not every word is signed. Every round trains CTC word readers on the
current order, asks readers that have not seen the clip where they see each word of its sentence, pools the answers over
all clips of the sentence, sorts the words by place and drops words that the readers cannot see. Rare words share one
class and stay near their spoken place. Glosses are used only to print how good the order is.

usage: order.py <corpus> [rounds=2] [folds=3] [epochs=16] [final=30] [least=5] [width=0.15] [auc=0.6] [out=order]
writes cache/<corpus>_<out>.pt (words with frames per training clip, as word_align.py) and plan/<corpus>_<out>_learned.json
(dropped words; signed order, place of every word in the signing and in the sentence for every training sentence)
"""

import collections
import json
import sys

import numpy as np
import torch
from content import content
from h2s_reader import recall
from kit import DEV, ROOT, pack
from word_align import features

from methods.plan_render_refine.signs import align, collate, train_reader

BINS, RARE = 48, "<rare>"


def concordant(order, gloss):
    """word pairs of a clip that also stand in its gloss: how many have the order of the gloss"""
    good = total = 0
    for w, g in zip(order, gloss):
        c, k = collections.Counter(g), collections.Counter(w)
        p = [g.index(q) for q in w if c[q] == 1 and k[q] == 1]
        good += sum(a < b for i, a in enumerate(p) for b in p[i + 1 :])
        total += len(p) * (len(p) - 1) // 2
    return 100 * good / max(1, total), total


@torch.no_grad()
def look(net, ft, ids, lab):
    """for every clip: log-probability of each of its words over 48 bins of relative time, and the best value of all words"""
    out, peak = {}, []
    ids = sorted(ids, key=lambda i: len(ft[i]))
    for s in range(0, len(ids), 64):
        part = ids[s : s + 64]
        lp, n = net(*collate([ft[i] for i in part]))
        for i, p, k in zip(part, lp, n.tolist()):
            p = p[:k]
            peak.append((i, p[:, 1:].amax(0).half().cpu()))
            if lab[i]:
                q = p[:, torch.tensor(lab[i], device=p.device)].T[None]
                q = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(q, (1, 1), mode="replicate"), 3, 1)
                out[i] = torch.nn.functional.interpolate(q, size=BINS, mode="linear", align_corners=False)[0].cpu().numpy()
    return out, peak


def visible(peak, lab, words):
    """per word: probability that a clip whose sentence has the word shows it more clearly than a clip without it"""
    i = [k for k, _ in peak]
    M = torch.stack([p for _, p in peak]).float()
    has = torch.zeros(M.shape, dtype=torch.bool)
    for r, k in enumerate(i):
        has[r, [w - 1 for w in lab[k]]] = True
    auc = np.full(words, np.nan)
    for s in range(0, words, 256):
        m, h = M[:, s : s + 256][:, : words - s].to(DEV), has[:, s : s + 256][:, : words - s].to(DEV)
        rank = m.argsort(0).argsort(0).float()
        a, b = h.sum(0).float(), (~h).sum(0).float()
        auc[s : s + 256] = (((rank * h).sum(0) - a * (a - 1) / 2) / (a * b)).cpu().numpy()
    return auc


def main(c, rounds=2, folds=3, epochs=16, final=30, least=5, width=0.15, auc=0.6, out="order"):
    d, v = pack(c), pack(c, "val")
    text, W = d["texts"], [content(c, t) for t in d["texts"]]
    V = [content(c, t) for t in v["texts"]]
    gloss = [[(content(c, g.lower().replace("-", " ")) or ["?"])[0] if c == "phoenix" else g for g in q] for q in d["gloss"]] if any(d["gloss"]) else None
    n = collections.Counter(w for s in W for w in s)
    words = sorted(w for w, k in n.items() if k >= least)
    ft, fv = features(c, "train", d), features(c, "val", v)
    key, ix = np.unique(text, return_inverse=True)
    fold = np.random.default_rng(0).permutation(len(key))[ix] % folds
    spoken = [[(k + 0.5) / len(s) for k in range(len(s))] for s in W]  # spoken place of every word: the prior
    if gloss:
        print("spoken order agrees with the gloss on %.1f%% of %d word pairs" % concordant(W, gloss), flush=True)

    def labels(order, words):
        index = {w: k + 1 for k, w in enumerate(words)}
        return [[index.get(w, len(words) + 1) for w in s] for s in order]

    def quality(net, words):
        h, name = [], [*words, RARE]
        with torch.no_grad():
            for s in range(0, len(fv), 32):
                lp, m = net(*collate(fv[s : s + 32]))
                for p, k in zip(lp.argmax(-1).cpu().numpy(), m.tolist()):
                    h.append([name[a - 1] for q, a in enumerate(p[:k]) if a and (q == 0 or a != p[q - 1])])
        a, b = recall(h, V), recall(h, V[1:] + V[:1])
        print(f"val words read {a['bag']:.1f}% (another sentence {b['bag']:.1f}%), precision {a['precision']:.1f}%", flush=True)

    order, dropped = W, []
    for r in range(rounds):
        lab, seen, peak = labels(order, words), {}, []
        for k in range(folds):
            use = [q if fold[i] != k else [] for i, q in enumerate(lab)]
            net = train_reader(ft, use, len(words) + 1, epochs=epochs, seed=r, log=lambda s: None)
            a, b = look(net, ft, [i for i in range(len(ft)) if fold[i] == k], lab)
            seen.update(a)
            peak += b
        a = visible(peak, lab, len(words))
        rows = sorted((float(q), w) for w, q in zip(words, a) if np.isfinite(q) and n[w] >= 30)
        print(f"round {r + 1}: least visible common words", " ".join(f"{w}:{q:.2f}" for q, w in rows[:25]), "| most visible", " ".join(f"{w}:{q:.2f}" for q, w in rows[-12:]))
        gone = {w for w, q in zip(words, a) if q + 0.29 / n[w] ** 0.5 < auc}  # one standard error of chance below the limit
        dropped += sorted(gone)
        total, now = {}, {}
        t = (np.arange(BINS) + 0.5) / BINS
        for i, s in seen.items():  # clips of one sentence share their order; their word lists are equal
            total[ix[i]] = total.get(ix[i], 0) + s
            now[ix[i]] = i
        new, old, place = {}, {}, {}
        for q, s in total.items():
            i = now[q]
            b = np.array(spoken[i])
            z = t[(s - (t[None] - b[:, None]) ** 2 / (2 * width**2)).argmax(1)]
            z = np.where(np.array(lab[i]) > len(words), b, z)  # rare words have no evidence of their own
            o = [k for k in np.lexsort((b, z)) if order[i][k] not in gone]
            new[q], old[q], place[q] = [order[i][k] for k in o], [spoken[i][k] for k in o], [round(float(z[k]), 3) for k in o]
        order, spoken = [new.get(q, []) for q in ix], [old.get(q, []) for q in ix]
        words = [w for w in words if w not in gone]
        print(f"round {r + 1}: words kept {len(words)}, per clip {np.mean([len(s) for s in order]):.2f}" + (" | agrees with the gloss on %.1f%% of %d word pairs" % concordant(order, gloss) if gloss else ""), flush=True)
    lab = labels(order, words)
    net = train_reader(ft, lab, len(words) + 1, epochs=final, log=lambda s: print(s, flush=True))
    quality(net, words)
    w = [[(order[i][k], a, b) for k, (_, a, b) in enumerate(q)] for i, q in enumerate(align(net, ft, lab))]
    size = np.array([b - a for q in w for _, a, b in q])
    print("aligned clips", sum(map(bool, w)), "of", len(w), "| frames per word", np.percentile(size, [5, 25, 50, 75, 95]))
    torch.save(w, ROOT / "cache" / f"{c}_{out}.pt")
    s = {text[i]: [order[i], place[ix[i]], spoken[i]] for i in range(len(text)) if order[i]}
    (ROOT / "plan" / f"{c}_{out}_learned.json").write_text(json.dumps(dict(dropped=dropped, sentences=s), ensure_ascii=False))


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], **{q: v if q == "out" else float(v) if q in ("width", "auc") else int(v) for q, v in k.items()})
