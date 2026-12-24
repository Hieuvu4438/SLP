"""New training pairs for the planner: a word of a sentence is exchanged for a word of the same kind, and its sign with it.

    links()   which sign stands for which word: IBM model 1 on (content words, names), a sign goes to the word that explains it best
    kinds()   words that a language model uses alike: nearest neighbours of the mean contextual states
    change()  one or two exchanges in a sentence whose word has exactly one sign, and whose new word has a sign of its own
usage: new_sentences.py <corpus> <run folder>      prints examples (CPU)
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from methods.plan_render_refine.content import content_spans
from methods.plan_render_refine.planner import LANGUAGE


def links(words, names, steps=12):
    """words, names: lists of lists -> t[word][sign], and for every sentence the word (index or -1) of every sign"""
    seen = Counter(v for q in names for v in set(q))
    t = defaultdict(lambda: defaultdict(float))
    for w, q in zip(words, names):
        for u in {*w, None}:
            for v in set(q):
                t[u][v] += 5.0 if u == v else 1.0
    for u in t:
        s = sum(t[u].values())
        t[u] = {v: c / s for v, c in t[u].items()}
    total = sum(seen.values())
    for _ in range(steps):
        n = defaultdict(lambda: defaultdict(float))
        for w, q in zip(words, names):
            us = [*dict.fromkeys(w), None]
            for v in set(q):
                p = np.array([t[u].get(v, 0) if u is not None else 0.3 * seen[v] / total for u in us])
                for u, x in zip(us, p / max(p.sum(), 1e-12)):
                    n[u][v] += x
        t = {u: {v: c / (sum(m.values()) + 1.0) for v, c in m.items()} for u, m in n.items()}  # +1: a word seen once is not sure
    out = []
    for w, q in zip(words, names):
        row = []
        for v in q:
            p = [t.get(u, {}).get(v, 0) for u in w]
            k = int(np.argmax(p)) if p else -1
            row.append(k if k >= 0 and p[k] > 0.3 else -1)
        out.append(row)
    return t, out


def part(word):
    """noun, place, person, time, number, adjective or verb; None for all else, which carries the grammar"""
    import jieba.posseg

    k = [f for _, f in jieba.posseg.lcut(word)]
    k = k[-1] if k else "x"
    return {"ns": "place", "nr": "person", "t": "time", "m": "number", "a": "adjective", "ad": "adjective", "v": "verb", "vn": "verb", "i": None, "l": None}.get(k, "noun" if k[0] == "n" else None)


def kinds(vectors, words, near=12, least=0.5):
    """word -> words that are used alike"""
    w = [u for u in words if u in vectors]
    x = np.stack([vectors[u] for u in w]).astype(np.float32)
    s = x @ x.T
    np.fill_diagonal(s, -1)
    kind = [part(u) for u in w]
    ok = np.array([[a is not None and a == b for b in kind] for a in kind])
    long = np.array([len(u) for u in w])
    s = np.where(ok & (np.abs(long[:, None] - long) <= 1), s, -1)
    top = np.argsort(-s, 1)[:, :near]
    return {u: [w[j] for j in top[i] if s[i, j] > least] for i, u in enumerate(w)}


class Exchange:
    def __init__(self, c, pairs, vectors, leave=()):
        """pairs = [(sentence, names)]; `leave` = names that are not used for this"""
        self.lang = LANGUAGE[c]
        self.spans = {t: content_spans(t, self.lang) for t, _ in pairs}
        words = [[w for w, *_ in self.spans[t]] for t, _ in pairs]
        self.t, L = links(words, [q for _, q in pairs])
        self.link = {t: k for (t, _), k in zip(pairs, L)}
        often = Counter(w for q in words for w in set(q))
        self.sign = {}  # word -> its sign, where one is clear
        for u, m in self.t.items():
            if u is not None and m:
                v = max(m, key=m.get)
                if m[v] > (0.4 if u == v else 0.6) and often[u] >= 2 and v not in leave:
                    self.sign[u] = v
        self.like = kinds(vectors, sorted(self.sign))

    def change(self, text, names, rng, most=2):
        """another sentence with its names, or None"""
        w, k = self.spans[text], self.link[text]
        free = [j for j, (u, *_) in enumerate(w) if k.count(j) == 1 and self.sign.get(u) == names[k.index(j)] and self.like.get(u) and [x for x, *_ in w].count(u) == 1]
        if not free:
            return None
        names, cut = list(names), []
        for j in rng.permutation(free)[: rng.integers(1, most + 1)]:
            u, a, b = w[j]
            v = str(rng.choice(self.like[u]))
            names[k.index(j)] = self.sign[v]
            cut.append((a, b, v))
        for a, b, v in sorted(cut, reverse=True):
            text = text[:a] + v + text[b:]
        return text, names


class Changing:
    """the training pairs, where every look at a sentence shows a changed one with probability `share`"""

    def __init__(self, pairs, exchange, share, seed=0):
        self.pairs, self.exchange, self.share, self.rng = pairs, exchange, share, np.random.default_rng(seed)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        z = self.exchange.change(*self.pairs[k], self.rng) if self.rng.random() < self.share else None
        return z or self.pairs[k]


def main(c, run):
    from kit import split

    from methods.plan_render_refine.sentence import Sentences

    tr = split(c, "train")
    named = json.loads((Path(run) / "signs.json").read_text())
    names = {}
    for r in (tr.inputs[i] for i in range(len(tr.inputs))):
        q = [g for g, _, _ in named.get(r["name"], [])]
        if len(q) > len(names.get(r["text"], [])):
            names[r["text"]] = q
    pairs = sorted(names.items())
    vec = Sentences("facebook/mbart-large-cc25", LANGUAGE[c], "cpu").vectors([t for t, _ in pairs])
    e, rng = Exchange(c, pairs, vec), np.random.default_rng(0)
    print(len(pairs), "sentences,", len(e.sign), "words with a clear sign,", sum(bool(v) for v in e.like.values()), "of them with words alike")
    for u in list(e.like)[:: max(1, len(e.like) // 25)]:
        print("  ", u, "->", e.sign[u], "| alike:", " ".join(e.like[u][:8]))
    n = 0
    for i in rng.permutation(len(pairs)):
        z = e.change(*pairs[i], rng)
        n += z is not None
    print(f"a change is possible in {100 * n / len(pairs):.0f} % of the sentences")
    for i in rng.permutation(len(pairs))[:25]:
        z = e.change(*pairs[i], rng)
        if z:
            print(pairs[i][0], " ".join(pairs[i][1]), "\n    =>", z[0], " ".join(z[1]))


if __name__ == "__main__":
    main(*sys.argv[1:])
