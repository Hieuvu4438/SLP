"""A gloss that the data write themselves: which signs, named by words, are in every training clip, and in which order. (GPU)

Nothing but motion and sentences is used. Two models teach each other for a few rounds:
  reader  CTC network, motion -> names of signs; a clip is always judged by a reader that has not seen its sentence
  table   t(v | u) = probability that the sign named v is made when the word u is in the sentence (IBM model 1 with a
          prior from the similarity of the language-model states); evidence of the sentence itself is left out
Every clip is decoded with both: log p(names | motion) + sum over names of log p(v | sentence) / p(v). So a word may be
left out, replaced by the more common word that is signed alike, moved, split into two signs, or a sign may be added that
no word asks for. How readily a name is written is set by a test that needs no gloss either: words of the own sentence
should be found as often as possible, words of another sentence as seldom as possible. Clips of one sentence agree on the
sequence that explains all of them best. Names that the readers see in the same frames are one sign and are merged into
the more common name. Glosses only print how good the result is.

Another test without gloss is printed for every round: a clip has to be recognised by its sentence among 256 sentences.

usage: selfgloss.py <corpus> [rounds=3] [folds=3] [epochs=16] [final=30] [least=5] [start=order|spoken] [out=self] [limit=0]
                    [joining=1]      0 = names are never merged
                    [apart=1]        smallest distance between two signs in steps of 4 frames
                    [cost=auto]      price of blank frames: chosen by the test above, or a number (0 = plain best path)
writes cache/<corpus>_<out>.pt (names with frames per training clip), plan/<corpus>_<out>_pairs.json (for planner.py) and
plan/<corpus>_<out>_asks.json {"asks": {word: {name: t(name | word)}}, "dropped": words that are not signed}
"""

import collections
import json
import sys

import numpy as np
import torch
from content import content
from kit import DEV, ROOT, pack
from numba import njit, prange
from order import concordant
from synonyms import word_vectors
from torch.nn import functional as F
from word_align import features

from methods.plan_render_refine.signs import align, collate, train_reader

RARE = "<rare>"


def nameless(words, asks, dropped):
    """the words of a sentence that stand behind its <rare> signs, in spoken order: never seen, or without a name"""
    return [w for w in words if w not in dropped and max(asks.get(w, {RARE: 1.0}).items(), key=lambda q: q[1])[0] == RARE]


@njit(cache=True)
def best_path(lp, bonus, most, apart=1):
    """CTC Viterbi over free sequences; lp [T,K+1] (0 = blank), bonus [K+1] once per name -> names in order

    The first frames of two names are at least `apart` steps from each other: a sign lasts a while. A name is kept at most
    `most` [K+1] times (its clearest places): the bonus is meant for one appearance."""
    T, K = lp.shape
    D = apart
    s, new = np.full((K, D), -1e18), np.empty((K, D))  # state: name or blank, steps since the last name began
    back = np.zeros((T, K, D), np.int32)  # previous name * D + previous age
    s[0, D - 1] = lp[0, 0]
    for k in range(1, K):
        s[k, 0] = lp[0, k] + bonus[k]
    for t in range(1, T):
        a, top, b, second = -1, -np.inf, -1, -np.inf  # best and second best state that may begin a name
        for k in range(K):
            v = s[k, D - 1]
            if v > top:
                b, second, a, top = a, top, k, v
            elif v > second:
                b, second = k, v
        new[:] = -1e18
        for g in range(D):  # blank, or the same name goes on
            h, j = min(g + 1, D - 1), 0
            for k in range(K):
                if s[k, g] > s[j, g]:
                    j = k
            if s[j, g] + lp[t, 0] > new[0, h]:
                new[0, h], back[t, 0, h] = s[j, g] + lp[t, 0], j * D + g
            for k in range(1, K):
                if s[k, g] + lp[t, k] > new[k, h]:
                    new[k, h], back[t, k, h] = s[k, g] + lp[t, k], k * D + g
        for k in range(1, K):
            u, v = (a, top) if a != k else (b, second)
            if v + bonus[k] + lp[t, k] > new[k, 0]:
                new[k, 0], back[t, k, 0] = v + bonus[k] + lp[t, k], u * D + D - 1
        s[:] = new
    i = int(np.argmax(s))
    k, g = i // D, i % D
    out, peak, high = [], [], -np.inf
    for t in range(T - 1, -1, -1):
        j, q = (back[t, k, g] // D, back[t, k, g] % D) if t else (-1, 0)
        if k:
            high = max(high, lp[t, k])
            if j != k:
                out.append(k)
                peak.append(high)
                high = -np.inf
        k, g = j, q
    keep = []
    for i in range(len(out)):
        better = 0
        for q in range(len(out)):
            if out[q] == out[i] and (peak[q] > peak[i] or (peak[q] == peak[i] and q < i)):
                better += 1
        if better < most[out[i]]:
            keep.append(out[i])
    return keep[::-1]


@njit(parallel=True, cache=True)
def decode_all(lp, n, bonus, most, apart=1):
    """lp [B,T,K+1], n frames, bonus [B,K+1], most [B,K+1] -> names [B,T] padded with 0"""
    out = np.zeros((lp.shape[0], lp.shape[1]), np.int32)
    for b in prange(lp.shape[0]):
        z = best_path(lp[b, : n[b]], bonus[b], most[b], apart)
        for i in range(len(z)):
            out[b, i] = z[i]
    return out


@njit(parallel=True, cache=True)
def match_all(lp, n, bonus):
    """lp [B,T,K+1], n frames, bonus [S,K+1] (column 0: constant of the sentence) -> [B,S] score of the best names"""
    out, K = np.zeros((lp.shape[0], bonus.shape[0])), lp.shape[2]
    for b in prange(lp.shape[0]):
        for q in range(bonus.shape[0]):
            s = np.full(K, -1e18)
            for k in range(1, K):
                s[k] = lp[b, 0, k] + bonus[q, k]
            s[0] = lp[b, 0, 0]
            for t in range(1, n[b]):
                a = 0
                for k in range(1, K):
                    if s[k] > s[a]:
                        a = k
                second = -1e18
                for k in range(K):
                    if k != a and s[k] > second:
                        second = s[k]
                top = s[a]
                for k in range(1, K):
                    c = (top if k != a else second) + bonus[q, k]
                    s[k] = (s[k] if s[k] >= c else c) + lp[b, t, k]
                s[0] = top + lp[b, t, 0]
            out[b, q] = s.max() + bonus[q, 0]
    return out


class Table:
    """t(v | u) for names v (rows) and words u (columns), with the similarity of the words as prior"""

    def __init__(self, sim, same, sents, strength=4.0, null=0.5):
        """sim [K,M]; same [M]: row of the word itself or of RARE; sents: word columns of every sentence"""
        self.prior = 0.5 * np.clip(sim, 0, 1) ** 2 * (sim > 0.3)
        self.prior[same, np.arange(len(same))] = 0.7
        self.a, self.null, self.sents = strength, null, sents
        self.n = np.bincount(np.concatenate(sents), minlength=len(same)).astype(np.float32)
        self.t, self.own = self.prior.copy(), [None] * len(sents)
        self.c = np.zeros_like(self.prior)

    def learn(self, found, base, steps=6):
        """found: per sentence {row: share of its clips with this name}"""
        self.base = base
        for _ in range(steps):
            c, own = np.zeros_like(self.c), []
            for u, f in zip(self.sents, found):
                v = np.fromiter(f, int, len(f))
                if not len(v) or not len(u):
                    own.append(None)
                    continue
                p = self.t[np.ix_(v, u)]
                r = np.fromiter(f.values(), np.float32, len(f))[:, None] * p / (p.sum(1, keepdims=True) + self.null * base[v, None])
                c[np.ix_(v, u)] += r
                own.append((v, r))
            self.c, self.own = c, own
            self.t = (c + self.a * self.prior) / (self.n + self.a)

    def bonus(self, s):
        """log p(v | sentence s) / p(v) for all names, without what the sentence itself taught"""
        u = self.sents[s]
        c, n = self.c[:, u], self.n[u]
        if self.own[s] is not None:
            v, r = self.own[s]
            c = c.copy()
            c[v] -= r
            n = n - 1
        t = np.clip((c + self.a * self.prior[:, u]) / (n + self.a), 0, 0.98)
        return np.log((1 - (1 - np.minimum(self.null * self.base, 0.9)) * np.prod(1 - t, 1)) / self.base)


def offer(table, s, alive, times):
    """bonus of every name for sentence s, and how often it may be written: as often as in the sentence, others once;
    <rare> only for the rare words of the sentence"""
    b, most = np.where(alive, table.bonus(s), -1e9), np.ones(len(alive) + 1, np.int64)
    for k, m in times[s].items():
        most[k + 1] = m
    if len(alive) - 1 not in times[s]:
        b[-1] = -1e9
    return np.r_[0.0, b], most


@torch.no_grad()
def balance(net, ft, groups, table, alive, times, rng, count=768, grid=(0, 0.5, 1, 1.5, 2, 2.5, 3, 4)):
    """how much blank frames cost: words of the own sentence found minus words of another sentence found is largest"""
    S = sorted(rng.permutation(sorted(groups))[:count], key=lambda s: len(ft[groups[s][0]]))
    rows = {s: set(times[s]) - {len(alive) - 1} for s in S}  # without <rare>
    other = dict(zip(S, [S[k] for k in rng.permutation(len(S))]))
    own, false, words, strange = (np.zeros(len(grid)) for _ in range(4))
    for a in range(0, len(S), 64):
        part = S[a : a + 64]
        lp, n = net(*collate([ft[groups[s][0]] for s in part]))
        lp, n = lp.cpu().numpy().astype(np.float64), n.cpu().numpy()
        B = [[np.stack(q) for q in zip(*(offer(table, s if own_ else other[s], alive, times) for s in part))] for own_ in (True, False)]
        for g, cost in enumerate(grid):
            q = lp.copy()
            q[..., 0] -= cost
            for z, s in zip(decode_all(q, n, *B[0]), part):
                own[g] += len({int(k) - 1 for k in z if k} & rows[s])
                words[g] += len(rows[s])
            for z, s in zip(decode_all(q, n, *B[1]), part):
                k_ = rows[other[s]] - rows[s]
                false[g] += len({int(k) - 1 for k in z if k} & k_)
                strange[g] += len(k_)
    hit, fa = own / words, false / strange
    g = int((hit - fa).argmax())
    return grid[g], f"blank cost {grid[g]}: own words found {100 * hit[g]:.0f}%, words of another sentence {100 * fa[g]:.0f}%"


@torch.no_grad()
def recognise(net, ft, groups, table, alive, times, rng, count=256):
    """rank of the own sentence among `count` sentences, one clip each: best path under log p(names | motion) plus the
    log-likelihood ratio of the names between the sentence and any sentence"""
    S = sorted(rng.permutation(sorted(groups))[:count], key=lambda s: len(ft[groups[s][0]]))
    lp, n = net(*collate([ft[groups[s][0]] for s in S]))
    base = np.minimum(table.base, 0.98)
    ratio = np.stack([offer(table, s, alive, times)[0][1:] for s in S])
    p = np.minimum(np.exp(ratio) * base, 0.98)
    off = np.where(alive, np.log1p(-p) - np.log1p(-base), 0)
    score = match_all(lp.cpu().numpy().astype(np.float64), n.cpu().numpy(), np.c_[off.sum(1), ratio - off])
    return (score > np.diag(score)[:, None]).sum(1)


@torch.no_grad()
def expect(net, ft, groups, table, alive, times, old, cost=0.0, size=64, seen=None, apart=1):
    """groups: {sentence: clips}; -> {sentence: names}, held-out log-likelihood of the old and the new sequences

    seen [K,K] collects how much two names light up in the same frames (values under 5% are left out)"""
    out, gain, todo = {}, [], sorted(groups, key=lambda s: len(ft[groups[s][0]]))
    while todo:
        part, k = [], 0
        while todo and k < size:
            part.append(todo.pop())
            k += len(groups[part[-1]])
        ids = [(s, i) for s in part for i in groups[s]]
        lp, n = net(*collate([ft[i] for _, i in ids]))
        if seen is not None:
            q = (lp.exp() * (torch.arange(lp.shape[1], device=lp.device)[None] < n[:, None])[..., None])[..., 1:].flatten(0, 1)
            q = q * (q >= 0.05)
            seen += q.T @ q
        lp = lp - cost * F.one_hot(torch.zeros(1, dtype=torch.long, device=lp.device), lp.shape[-1])
        b, most = (np.stack(q) for q in zip(*(offer(table, s, alive, times) for s in part)))
        at = {s: q for q, s in enumerate(part)}
        z = decode_all(lp.cpu().numpy().astype(np.float64), n.cpu().numpy(), b[[at[s] for s, _ in ids]], most[[at[s] for s, _ in ids]], apart)
        cand = collections.defaultdict(list)
        for (s, _), q in zip(ids, z):
            q = tuple(int(x) for x in q if x)
            if q and q not in cand[s]:
                cand[s].append(q)
        for s in part:
            if old[s] and tuple(old[s]) not in cand[s]:
                cand[s].append(tuple(old[s]))
        pairs = [(j, s, q) for j, (s, _) in enumerate(ids) for q in cand[s]]
        if not pairs:
            continue
        J = torch.tensor([j for j, _, _ in pairs])
        y = torch.tensor([x for *_, q in pairs for x in q])
        ll = -F.ctc_loss(lp[J.to(lp.device)].transpose(0, 1), y.to(lp.device), n.cpu()[J], torch.tensor([len(q) for *_, q in pairs]), reduction="none").cpu().numpy()
        score, raw = collections.defaultdict(float), collections.defaultdict(float)
        for (_, s, q), v in zip(pairs, ll):
            raw[s, q] += max(-1e4, float(v))
            score[s, q] += max(-1e4, float(v)) + b[at[s]][list(q)].sum()
        for s in part:
            if cand[s]:
                out[s] = list(max(cand[s], key=lambda q: score[s, q]))
                if old[s]:
                    gain.append((raw[s, tuple(old[s])] / len(groups[s]), raw[s, tuple(out[s])] / len(groups[s])))
    return out, np.mean(gain, 0)


def merge(seen, count, sim, alive, strong=0.6, weak=0.3, near=0.35):
    """name -> the more common name that is signed alike, or itself

    A name joins another one that lights up at least `strong` times as much as itself in the same frames; `weak` is
    enough if the meanings are near."""
    c = seen.cpu().numpy()
    r = c / np.maximum(np.diag(c), 1e-6)[:, None]
    to, k = np.arange(len(count)), len(count) - 1  # the last one is <rare>
    order = sorted(np.flatnonzero(alive[:k]), key=lambda v: (count[v], v))
    rank = {v: i for i, v in enumerate(order)}
    more = np.full(len(count), -1)
    more[list(rank)] = list(rank.values())
    for v in order:
        ok = (more > rank[v]) & ((r[v] >= strong) | ((r[v] >= weak) & (sim[v] >= near)))
        if ok.any() and np.diag(c)[v] > 0.05:
            to[v] = int(np.where(ok, r[v] + 0.5 * sim[v], -1).argmax())
    for v in reversed(order):  # from the most common one: follow the chain to its end
        to[v] = to[to[v]]
    return to


def ties(z, gloss):
    """name -> the sign it goes with most (log-likelihood style score); used for printing only"""
    G = [set(g) for g in gloss]
    m, n, pair = collections.Counter(g for q in G for g in q), collections.Counter(v for q in z for v in set(q)), collections.defaultdict(collections.Counter)
    for q, g in zip(z, G):
        for v in set(q):
            pair[v].update(g)
    return {v: max(q, key=lambda g: q[g] * np.log(q[g] * len(z) / (n[v] * m[g]))) for v, q in pair.items() if q}


def check(z, gloss, best=None):
    """names per clip against the gloss, every name standing for its tied sign"""
    G, best = [set(g) for g in gloss], best or ties(z, gloss)
    z = [[v for v in q if v in best] for q in z]
    hit = [len({best.get(v) for v in q} & g) for q, g in zip(z, G)]
    order = concordant([[best.get(v, "?") for v in q] for q in z], gloss)
    return f"signs of the gloss reached {100 * sum(hit) / sum(map(len, G)):.1f}%, right among the names {100 * sum(hit) / max(1, sum(len({best.get(v) for v in q}) for q in z)):.1f}%, order {order[0]:.1f}%"


def main(c, rounds=3, folds=3, epochs=16, final=30, least=5, start="order", out="self", limit=0, joining=1, cost="auto", apart=1):
    d = pack(c)
    text, W = d["texts"], [content(c, t) for t in d["texts"]]
    ft = features(c, "train", d)
    n = collections.Counter(w for s in W for w in set(s))
    vocab = sorted(n)
    X, _ = word_vectors(c, None, text, W, vocab)
    f = ROOT / "plan" / f"{c}_{start}_learned.json"  # start=spoken: all content words, in spoken order
    first = json.loads(f.read_text()) if start != "spoken" else dict(dropped=[], sentences={t: [s] for t, s in zip(text, W)})
    gone = set(first["dropped"])
    names = [w for w in vocab if n[w] >= least and w not in gone] + [RARE]
    row = {w: k for k, w in enumerate(names)}
    key, ix = np.unique(np.array(text, dtype=object), return_inverse=True)
    if limit:
        key = key[:limit]
    groups = collections.defaultdict(list)
    for i, s in enumerate(ix):
        if s < len(key):
            groups[int(s)].append(i)
    col = {w: k for k, w in enumerate(vocab)}
    sents = [np.array(sorted({col[w] for w in W[groups[s][0]]}), int) for s in range(len(key))]
    sim = np.r_[X[[col[w] for w in names[:-1]]] @ X.T, np.zeros((1, len(vocab)), np.float32)]
    same = np.array([row.get(w, len(names) - 1) for w in vocab])
    alike = np.zeros((len(names), len(names)), np.float32)  # similarity of the names among themselves
    alike[:, :-1] = sim[:, [col[w] for w in names[:-1]]]
    table = Table(sim, same, sents)
    table.prior[:, [col[w] for w in gone if w in col]] *= 0  # words that no reader sees ask for nothing
    # rows are 0-based, labels of the reader 1-based (0 = blank)
    lab = [[row.get(w, len(names) - 1) + 1 for w in first["sentences"].get(t, [[]])[0]] for t in key]

    def appear():
        """how often every name is asked for by the sentence"""
        return [collections.Counter(int(same[col[w]]) for w in W[groups[s][0]] if w not in gone) for s in range(len(key))]

    times = appear()
    fold = np.random.default_rng(0).permutation(len(key)) % folds
    alive, gloss = np.ones(len(names), bool), d["gloss"] if any(d["gloss"]) else None
    clips = [i for s in range(len(key)) for i in groups[s]]
    of = {i: s for s in groups for i in groups[s]}

    def report(tag):
        z = [[names[k - 1] for k in lab[of[i]]] for i in clips]
        inside = np.mean([w in W[i] for i, q in zip(clips, z) for w in q])
        used = len({w for q in z for w in q})
        print(f"{tag}: names in use {used}, per clip {np.mean([len(q) for q in z]):.2f}, written in the sentence {100 * inside:.1f}%, <rare> {100 * np.mean([w == RARE for q in z for w in q]):.1f}%" + (" | " + check(z, [gloss[i] for i in clips]) if gloss else ""), flush=True)

    report("start")
    for r in range(rounds):
        base = np.bincount([k - 1 for i in clips for k in set(lab[of[i]])], minlength=len(names)) / len(clips)
        base = np.maximum(base, 1 / len(clips))
        table.learn([{k - 1: 1.0 for k in lab[s]} for s in range(len(key))], base)
        new, lls, ranks, seen = {}, [], [], torch.zeros(len(names), len(names), device=DEV)
        for k in range(folds):
            use = [lab[of[i]] if i in of and fold[of[i]] != k else [] for i in range(len(ft))]
            net = train_reader(ft, use, len(names), epochs=epochs, seed=r, log=lambda s: None)
            mine = {s: groups[s] for s in range(len(key)) if fold[s] == k}
            price, says = balance(net, ft, mine, table, alive, times, np.random.default_rng(r)) if cost == "auto" else (float(cost), f"blank cost {cost}")
            ranks.append(recognise(net, ft, mine, table, alive, times, np.random.default_rng(100 + k)))
            print("  ", says, flush=True)
            z, g = expect(net, ft, mine, table, alive, times, lab, price, seen=seen, apart=apart)
            new.update(z)
            lls.append(g)
        ranks = np.concatenate(ranks)
        print(f"   names before this round: the own sentence is recognised in {100 * (ranks == 0).mean():.1f}% of the clips, mean reciprocal rank {(1 / (1 + ranks)).mean():.3f}", flush=True)
        lab = [new.get(s) or lab[s] for s in range(len(key))]
        a = np.bincount([k - 1 for i in clips for k in set(lab[of[i]])], minlength=len(names))
        alive = a >= least  # names that hardly occur any more are not offered again
        print("held-out log-likelihood per clip, before and after decoding:", np.mean(lls, 0).round(2))
        report(f"round {r + 1}")
        to = merge(seen, a, alike, alive) if joining else np.arange(len(names))
        moved = [v for v in np.flatnonzero(alive) if to[v] != v]
        pick = np.random.default_rng(r).permutation(moved)[:40]
        z = [[k - 1 for k in lab[of[i]]] for i in clips]
        say = ""
        if gloss and len(moved):
            best = ties(z, [gloss[i] for i in clips])
            say = f", {100 * np.mean([best.get(v) == best.get(to[v]) for v in moved]):.0f}% with the same sign in the gloss (another pair {100 * np.mean([best.get(v) == best.get(w) for v, w in zip(moved, np.random.default_rng(0).permutation(to[moved]))]):.0f}%)"
        print(f"   merged {len(moved)} names{say}:", "  ".join(f"{names[v]}>{names[to[v]]}" for v in pick), flush=True)
        alive &= to == np.arange(len(names))
        for v in moved:
            table.prior[to[v]] = np.maximum(table.prior[to[v]], table.prior[v])
            alike[to[v]] = np.maximum(alike[to[v]], alike[v])
            alike[:, to[v]] = np.maximum(alike[:, to[v]], alike[:, v])
        same = to[same]
        table.prior[same, np.arange(len(same))] = np.where(np.isin(vocab, list(gone)), 0, 0.7)
        lab = [[int(to[k - 1]) + 1 for k in q] for q in lab]
        lab = [[k for j, k in enumerate(q) if not j or k != q[j - 1]] for q in lab]
        times = appear()
        report("   after merging")
        t = table.t.copy()
        t[same, np.arange(len(vocab))] = 0
        big = sorted(((float(t[:, k].max()), w, names[int(t[:, k].argmax())]) for w, k in col.items() if n[w] >= 20), reverse=True)
        print("   words signed like another word:", "  ".join(f"{w}>{p} {q:.2f}" for q, w, p in big[:30]), flush=True)
    lab = [[k for k in q if alive[k - 1]] for q in lab]
    net = train_reader(ft, [lab[of[i]] if i in of else [] for i in range(len(ft))], len(names), epochs=final, log=lambda s: print(s, flush=True))
    w = [[(names[g - 1], a, b) for g, a, b in q] for q in align(net, ft, [lab[of[i]] if i in of else [] for i in range(len(ft))])]
    base = np.maximum(np.bincount([k - 1 for i in clips for k in set(lab[of[i]])], minlength=len(names)) / len(clips), 1 / len(clips))
    table.learn([{k - 1: 1.0 for k in lab[s]} for s in range(len(key))], base)
    asks = {}
    for u, k in col.items():
        t = np.where(alive, table.t[:, k], 0)
        if u not in gone and t.max() >= 0.15:
            asks[u] = {names[q]: round(float(t[q]), 3) for q in np.flatnonzero(t >= 0.15)}
    (ROOT / "plan" / f"{c}_{out}_asks.json").write_text(json.dumps(dict(asks=asks, dropped=sorted(gone)), ensure_ascii=False))
    # <rare> is one of the rare words of its sentence; the k-th one is the k-th rare word
    seen = 0
    for i in clips:
        r = nameless(W[i], asks, gone)
        q = [k for k, x in enumerate(w[i]) if x[0] == RARE]
        for k, x in zip(q, r):
            w[i][k] = (x, *w[i][k][1:])
        seen += min(len(q), len(r))
    print("clips with frames", sum(map(bool, w)), "of", len(clips), "| <rare> that got a word", seen)
    torch.save(w, ROOT / "cache" / f"{c}_{out}.pt")
    pairs = sorted({(key[s], " ".join(names[k - 1] for k in lab[s])) for s in range(len(key)) if lab[s]})
    (ROOT / "plan" / f"{c}_{out}_pairs.json").write_text(json.dumps(pairs, ensure_ascii=False))
    if gloss:  # reading real validation motion, names turned into signs
        va = pack(c, "val")
        fv = features(c, "val", va)
        h = []
        with torch.no_grad():
            for s in range(0, len(fv), 32):
                lp, m = net(*collate(fv[s : s + 32]))
                for p, k in zip(lp.argmax(-1).cpu().numpy(), m.tolist()):
                    h.append([names[a - 1] for q, a in enumerate(p[:k]) if a and (q == 0 or a != p[q - 1])])
        best = ties([[names[k - 1] for k in lab[of[i]]] for i in clips], [gloss[i] for i in clips])
        print(f"final reader on real validation motion, {np.mean([len(q) for q in h]):.2f} names per clip:", check(h, va["gloss"], best))
    print("examples")
    for s in np.random.default_rng(1).choice(len(key), 12, replace=False):
        print("  ", key[s], "->", " ".join(names[k - 1] for k in lab[s]), "| gloss:", " ".join(gloss[groups[s][0]]) if gloss else "")


if __name__ == "__main__":
    print(DEV)
    k = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], **{q: v if q in ("out", "start", "cost") else int(v) for q, v in k.items()})
