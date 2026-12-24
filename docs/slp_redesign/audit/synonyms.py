"""Words that are signed alike, found without gloss: does the class of word v light up in the clips of word r, although v
is not in their sentences? Readers that have not seen the clip (order_scan.py) give the evidence, the language model a
prior. (CPU)

score(r, v) = z-score of the mean rank of v's best probability over the clips of r + weight * similarity of the word states
A word with fewer than `most` clips leans on the best more common word (its parent) if the score reaches `limit`. For a
training sentence the evidence comes from the other sentences only, so that a link is as reliable in training as it is in
a new sentence. Without evidence (a word never seen elsewhere) the similarity alone decides, from `similar` on.
usage: synonyms.py <corpus> [weight=8] [least=20] [most=100] [limit=5] [similar=0.4] [order=order]
writes plan/<corpus>_links.json = {sentence: {word: parent}} for training and validation; prints checks against the gloss
(nothing is learned from it)
"""

import collections
import json
import sys

import numpy as np
import torch
from content import content
from kit import ROOT, pack
from t2m import Encoder


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-6)


def states(enc, texts, plans):
    """mean language-model state of every plan item of every sentence"""
    out, order = [None] * len(texts), sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for s in range(0, len(order), 64):
        ids = order[s : s + 64]
        h, _, at = enc([texts[i] for i in ids], [(plans[i], None) for i in ids])
        for i, y in zip(ids, (at @ h).cpu().numpy()):
            out[i] = y[1 : len(plans[i]) + 1]
    return out


def word_vectors(c, enc, texts, plans, vocab):
    """mean state of every word over its places in the training sentences, centred, unit length; and the centre"""
    f = ROOT / "cache" / f"{c}_wordvec.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if "mean" in z and list(z["words"]) == vocab:
            return z["x"], z["mean"]
    x, n, ix = np.zeros((len(vocab), 1024)), np.zeros(len(vocab)), {w: k for k, w in enumerate(vocab)}
    seen = {t: p for t, p in zip(texts, plans) if p}
    for p, y in zip(seen.values(), states(enc, list(seen), list(seen.values()))):
        for w, q in zip(p, y):
            x[ix[w]] += q
            n[ix[w]] += 1
    x /= n[:, None]
    mean = x.mean(0)
    x = unit(x - mean).astype(np.float32)
    np.savez(f, words=np.array(vocab), x=x, mean=mean)
    return x, mean


def main(c, weight=8.0, least=20, most=100, limit=5.0, similar=0.4, order="order"):
    d, z, enc = pack(c), torch.load(ROOT / "cache" / f"{c}_peaks.pt", weights_only=False), Encoder(c, True)
    f = ROOT / "plan" / f"{c}_{order}_learned.json"
    silent = set(json.loads(f.read_text())["dropped"]) if f.exists() else set()  # words that nobody signs lead nowhere
    W = [content(c, t) for t in d["texts"]]
    n = collections.Counter(w for s in W for w in set(s))
    vocab = sorted(n)
    X, mean = word_vectors(c, enc, d["texts"], W, vocab)
    at = {w: k for k, w in enumerate(vocab)}
    clips, words = np.array(z["clips"]), z["words"]
    big = [k for k, w in enumerate(words) if n[w] >= least and w not in silent]
    U = (z["peak"][:, big].float().argsort(0).argsort(0).float() / (len(clips) - 1)).numpy()  # rank of every clip per class
    name = [words[k] for k in big]
    has = np.zeros(U.shape, bool)
    col, row = {w: k for k, w in enumerate(name)}, {i: r for r, i in enumerate(clips)}
    where = collections.defaultdict(list)
    for i, s in enumerate(W):
        for w in set(s):
            if i in row:
                where[w].append(row[i])
                if w in col:
                    has[row[i], col[w]] = True
    V, size = np.stack([X[at[w]] for w in name]), np.array([n[w] for w in name])
    S = X @ V.T
    text = [d["texts"][i] for i in clips]

    def parent(a, total, count, m):
        """best class for word a given summed ranks over m clips, `count` of them without the class in their sentence"""
        free = size > n[vocab[a]]
        if not m:
            q = np.where(free, S[a], -9)
            return name[int(q.argmax())] if q.max() >= similar else None
        e = (total / np.maximum(count, 1) - 0.5) / 0.2887 * np.sqrt(np.maximum(count, 1))
        q = np.where(free & (count >= max(1, 0.5 * m)), e + weight * S[a], -99)
        return name[int(q.argmax())] if q.max() >= limit else None

    links, full = collections.defaultdict(dict), {}
    for a, r in enumerate(vocab):
        if n[r] >= most or r in silent:
            continue
        q = np.array(where[r], int)
        u, k = np.where(has[q], 0, U[q]), (~has[q]).astype(np.float32)
        total, count = u.sum(0), k.sum(0)
        full[r] = parent(a, total, count, len(q))
        by = collections.defaultdict(list)
        for j, i in enumerate(q):
            by[text[i]].append(j)
        for t, js in by.items():
            v = parent(a, total - u[js].sum(0), count - k[js].sum(0), len(q) - len(js))
            if v:
                links[t][r] = v
    v = pack(c, "val")
    P = [[w for w in content(c, t) if w not in silent] for t in v["texts"]]
    new = [[w for w in s if w not in n] for s in P]
    ids = [i for i in range(len(P)) if new[i]]
    late = {}
    for i, y in zip(ids, states(enc, [v["texts"][i] for i in ids], [new[i] for i in ids])):
        q = unit(y - mean) @ V.T
        late[i] = {w: name[int(u.argmax())] for w, u in zip(new[i], q) if u.max() >= similar}
    known = {t: dict(q) for t, q in links.items()}
    for i, t in enumerate(v["texts"]):
        known[t] = {**{w: full[w] for w in P[i] if full.get(w)}, **late.get(i, {})}
    (ROOT / "plan" / f"{c}_links.json").write_text(json.dumps(known, ensure_ascii=False))
    share = np.mean([w in links.get(t, {}) for t, s in zip(d["texts"], W) for w in s if w not in silent])
    print(c, f"words {len(vocab)}, with a parent {sum(map(bool, full.values()))} | words of a sentence with a parent: training {share:.2f}, validation {np.mean([w in known[t] for t, s in zip(v['texts'], P) for w in s]):.2f} | validation words never seen {sum(map(len, new))}, with a parent {sum(map(len, late.values()))}")
    if any(d["gloss"]):
        check(d, W, v, P, n, links, full, known)
    rng = np.random.default_rng(0)
    for a, b in ((1, 1), (2, 4), (5, 9), (10, 19), (20, 99)):
        R = [r for r in vocab if a <= n[r] <= b and full.get(r)]
        print(f"--- words in {a}-{b} clips with a parent: {len(R)} of {sum(a <= n[r] <= b for r in vocab)}:", "  ".join(f"{r}>{full[r]}" for r in rng.choice(R, min(len(R), 25), replace=False)))


def check(d, W, v, P, n, links, full, known):
    """is the sign that goes with the parent in the gloss of the clip? and how much of the gloss does a sentence reach?"""
    G = [set(g) for g in d["gloss"]]
    m = collections.Counter(g for q in G for g in q)
    pair = collections.defaultdict(collections.Counter)
    for s, q in zip(W, G):
        for w in set(s):
            pair[w].update(q)
    # the gloss most tied to a word (log-likelihood style score)
    tied = {w: max(q, key=lambda g: q[g] * np.log(q[g] * len(W) / (n[w] * m[g]))) for w, q in pair.items() if q}
    rng = np.random.default_rng(0)
    for tag, T, S, H in (("training", d["texts"], W, d["gloss"]), ("validation", v["texts"], P, v["gloss"])):
        row, look = [], links if tag == "training" else known
        for a, b in ((0, 4), (5, 9), (10, 19), (20, 99)):
            c = [(look[t][w], w, set(g)) for t, s, g in zip(T, S, H) for w in s if a <= n[w] <= b and w in look.get(t, {})]
            other = rng.permutation([p for p, *_ in c]) if c else []
            row.append(f"{a}-{b} clips {100 * np.mean([tied[p] in g for p, _, g in c] or [0]):.0f} ({100 * np.mean([tied[o] in g for o, (*_, g) in zip(other, c)] or [0]):.0f})")
        print(f"   sign of the parent is in the gloss of the {tag} clip, % (parent of another word): ", " | ".join(row))
    for tag, least, link in (("words >= 5 clips", 5, False), ("words >= 1 clip", 1, False), ("words >= 5 clips, others through parents", 5, True), ("words >= 20 clips, others through parents", 20, True)):
        hit = said = signs = 0
        for t, s, g in zip(v["texts"], P, v["gloss"]):
            out = {tied[q] for w in s if (q := w if n[w] >= least else known[t].get(w) if link else None) in tied}
            hit, said, signs = hit + len(out & set(g)), said + len(out), signs + len(set(g))
        print(f"   validation, {tag}: signs of the gloss reached {100 * hit / signs:.1f}%, right among those named {100 * hit / said:.1f}%")


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], **{q: int(v) if q in ("least", "most") else v if q == "order" else float(v) for q, v in k.items()})
