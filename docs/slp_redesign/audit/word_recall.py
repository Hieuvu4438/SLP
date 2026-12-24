"""Which signs does a gloss-free system miss? Every sign of the validation gloss is sorted by how the sentence leads to it,
and by how often that word occurs in training; the independent reader says whether it is there. (CPU)

usage: word_recall.py <corpus> <system> [...]
"""

import collections
import sys

import numpy as np
from content import content
from kit import Judge, fk_model, pack, split
from parts import outputs


def tied(c):
    """word -> the gloss that goes with it most (log-likelihood style score), number of clips of the word"""
    d = pack(c)
    G, W = [set(g) for g in d["gloss"]], [set(content(c, t)) for t in d["texts"]]
    m, n, pair = collections.Counter(g for q in G for g in q), collections.Counter(w for s in W for w in s), collections.defaultdict(collections.Counter)
    for s, q in zip(W, G):
        for w in s:
            pair[w].update(q)
    best = {w: max(q, key=lambda g: q[g] * np.log(q[g] * len(W) / (n[w] * m[g]))) for w, q in pair.items() if q}
    return best, n, m


def main(c, *names):
    from recog import align, batched, decode

    v, sp, fk = pack(c, "val"), split(c), fk_model()
    best, n, m = tied(c)
    net, ix = Judge(c, ("judge",)).net["judge"]
    kind = []
    for t, g in zip(v["texts"], v["gloss"]):
        W = content(c, t)
        by = {best[w]: n[w] for w in sorted(W, key=lambda w: n[w]) if w in best}
        kind.append([("no word", 0) if s not in by else ("word", by[s]) for s in g])
    bins = [("word in 1-4 clips", "word", 1, 4), ("5-19", "word", 5, 19), ("20-99", "word", 20, 99), ("100+", "word", 100, 10**9), ("no word leads to it", "no word", 0, 0)]
    K = [k for s in kind for k in s]
    print(c, "signs", len(K), "|", " | ".join(f"{t} {100 * np.mean([k == q and a <= x <= b for k, x in K]):.0f}%" for t, q, a, b in bins))
    for name in names:
        p = outputs(c, name, sp)
        hyp = decode(net, batched(fk, [np.asarray(p[i], np.float32) for i in range(len(v["texts"]))]))
        hit = []
        for h, g in zip(hyp, v["gloss"]):
            y = np.zeros(len(g), bool)
            y[align(h, [ix.get(s, -1) for s in g])[1]] = True
            hit += y.tolist()
        hit = np.array(hit)
        print(f"   {name:24s} all {100 * hit.mean():.1f} | " + " | ".join(f"{100 * hit[[k == q and a <= x <= b for k, x in K]].mean():.1f}" for _, q, a, b in bins) + f" | signs read per clip {np.mean([len(h) for h in hyp]):.1f} (gloss {np.mean([len(g) for g in v['gloss']]):.1f}), right {100 * hit.sum() / sum(map(len, hyp)):.0f}%", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
