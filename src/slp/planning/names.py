"""A gloss that the data write themselves: the signs of every training clip, named by words, without any annotation.

Only motion and sentences are used. Two models teach each other for a few rounds:

reader  CTC network, motion -> names of signs. A clip is always judged by a reader that has not seen its sentence.
table   t(v | u) = probability that the sign named v is made when the word u is in the sentence: IBM model 1, the prior is
        the word itself, then the words that a language model finds similar. When the clips of a sentence are read, the
        evidence that this sentence gave to the table is left out.

Every clip is read with both: log p(names | motion) + sum over the names of log p(v | sentence) / p(v). So a word may be left
out, replaced by a more common word that is signed alike, moved to its place in the signing, or split, and a sign may be
added that no word stands for. How readily names are written is chosen so that the words of the own sentence are found as
often as possible and the words of another sentence as seldom as possible. The clips of one sentence agree on the sequence
that explains all of them best. Names that light up in the same frames are one sign: the rarer one joins the more common.

The rounds end by themselves: names are kept only if clips are recognised better by them, that is, if the held-out readers
rank the own sentence of a clip higher among other sentences than with the names before.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch
from numba import njit, prange
from torch import Tensor
from torch.nn import functional as F

from .reader import SignReader, collate, train_reader

RARE = "<rare>"  # one class for all words with too few clips
COSTS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)  # log-prices of leaving a step blank


@njit(cache=True)
def best_path(lp, bonus, most, apart):
    """CTC Viterbi over free sequences; lp [T,K+1] (0 = blank), bonus [K+1] added when a name is written -> names in order

    The first frames of two names are at least `apart` steps from each other, because a sign lasts a while. A name is kept
    at most `most` [K+1] times, in its clearest places: the bonus is meant for so many appearances."""
    T, K = lp.shape
    s, new = np.full((K, apart), -1e18), np.empty((K, apart))  # state: name or blank, steps since the last name began
    back = np.zeros((T, K, apart), np.int32)  # previous name * apart + previous age
    s[0, apart - 1] = lp[0, 0]
    for k in range(1, K):
        s[k, 0] = lp[0, k] + bonus[k]
    for t in range(1, T):
        a, top, b, second = -1, -np.inf, -1, -np.inf  # best and second best state from which a name may begin
        for k in range(K):
            v = s[k, apart - 1]
            if v > top:
                b, second, a, top = a, top, k, v
            elif v > second:
                b, second = k, v
        new[:] = -1e18
        for g in range(apart):  # blank, or the same name goes on
            h, j = min(g + 1, apart - 1), 0
            for k in range(K):
                if s[k, g] > s[j, g]:
                    j = k
            if s[j, g] + lp[t, 0] > new[0, h]:
                new[0, h], back[t, 0, h] = s[j, g] + lp[t, 0], j * apart + g
            for k in range(1, K):
                if s[k, g] + lp[t, k] > new[k, h]:
                    new[k, h], back[t, k, h] = s[k, g] + lp[t, k], k * apart + g
        for k in range(1, K):
            u, v = (a, top) if a != k else (b, second)
            if v + bonus[k] + lp[t, k] > new[k, 0]:
                new[k, 0], back[t, k, 0] = v + bonus[k] + lp[t, k], u * apart + apart - 1
        s[:] = new
    i = int(np.argmax(s))
    k, g = i // apart, i % apart
    out, peak, high = [], [], -np.inf
    for t in range(T - 1, -1, -1):
        j, q = (back[t, k, g] // apart, back[t, k, g] % apart) if t else (-1, 0)
        if k:
            high = max(high, lp[t, k])
            if j != k:
                out.append(k)
                peak.append(high)
                high = -np.inf
        k, g = j, q
    keep = []
    for i in range(len(out)):
        clearer = 0
        for q in range(len(out)):
            if out[q] == out[i] and (peak[q] > peak[i] or (peak[q] == peak[i] and q < i)):
                clearer += 1
        if clearer < most[out[i]]:
            keep.append(out[i])
    return keep[::-1]


@njit(parallel=True, cache=True)
def best_paths(lp, n, bonus, most, apart):
    """lp [B,T,K+1], n frames, bonus and most [B,K+1] -> names [B,T] padded with 0"""
    out = np.zeros((lp.shape[0], lp.shape[1]), np.int32)
    for b in prange(lp.shape[0]):
        z = best_path(lp[b, : n[b]], bonus[b], most[b], apart)
        for i in range(len(z)):
            out[b, i] = z[i]
    return out


@njit(parallel=True, cache=True)
def match(lp, n, bonus):
    """lp [B,T,K+1], n frames, bonus [S,K+1] (column 0 = constant of the sentence) -> [B,S] score of the best names"""
    out, K = np.zeros((lp.shape[0], bonus.shape[0])), lp.shape[2]
    for b in prange(lp.shape[0]):
        for q in range(bonus.shape[0]):
            s = lp[b, 0] + bonus[q]
            s[0] = lp[b, 0, 0]
            for t in range(1, n[b]):
                a = int(np.argmax(s))
                top, second = s[a], -np.inf  # best state, and best other state
                for k in range(K):
                    if k != a and s[k] > second:
                        second = s[k]
                for k in range(1, K):
                    s[k] = max(s[k], (top if k != a else second) + bonus[q, k]) + lp[b, t, k]
                s[0] = top + lp[b, t, 0]
            out[b, q] = s.max() + bonus[q, 0]
    return out


class Table:
    """t(v | u) for names v (rows) and words u (columns)"""

    def __init__(self, similar: np.ndarray, own: np.ndarray, sentences: list[np.ndarray], strength: float = 4.0, null: float = 0.5):
        """similar [names, words] in [-1,1]; own [words] = row of the word itself or of RARE; sentences = their word columns"""
        self.prior = 0.5 * np.clip(similar, 0, 1) ** 2 * (similar > 0.3)
        self.prior[own, np.arange(len(own))] = 0.7
        self.strength, self.null, self.sentences = strength, null, sentences
        self.n = np.bincount(np.concatenate(sentences), minlength=len(own)).astype(np.float32)
        self.t, self.count, self.given = self.prior.copy(), np.zeros_like(self.prior), [None] * len(sentences)

    def learn(self, found: list[set[int]], base: np.ndarray, steps: int = 6) -> None:
        """found = names (rows) of every sentence, base = share of the clips with each name"""
        self.base = base
        for _ in range(steps):
            count, self.given = np.zeros_like(self.count), []
            for u, f in zip(self.sentences, found):
                v = np.fromiter(sorted(f), int, len(f))
                p = self.t[np.ix_(v, u)]
                r = p / (p.sum(1, keepdims=True) + self.null * base[v, None])
                count[np.ix_(v, u)] += r
                self.given.append((v, r))
            self.count = count
            self.t = (count + self.strength * self.prior) / (self.n + self.strength)

    def bonus(self, s: int) -> np.ndarray:
        """log p(v | sentence s) / p(v) of all names, without the evidence that the sentence itself gave"""
        u = self.sentences[s]
        count, n = self.count[:, u], self.n[u]
        if self.given[s] is not None:
            v, r = self.given[s]
            count[v] -= r
            n = n - 1
        t = np.clip((count + self.strength * self.prior[:, u]) / (n + self.strength), 0, 0.98)
        return np.log((1 - (1 - np.minimum(self.null * self.base, 0.9)) * np.prod(1 - t, 1)) / self.base)


def offer(table: Table, s: int, alive: np.ndarray, times: list[Counter]) -> tuple[np.ndarray, np.ndarray]:
    """bonus of every name for sentence s, and how often it may be written: as often as its word is said, others once;
    RARE only for the rare words of the sentence"""
    bonus, most = np.where(alive, table.bonus(s), -1e9), np.ones(len(alive) + 1, np.int64)
    for k, m in times[s].items():
        most[k + 1] = m
    if len(alive) - 1 not in times[s]:
        bonus[-1] = -1e9
    return np.r_[0.0, bonus], most


def read(net: SignReader, clips: list[Tensor]) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        return net(*collate(clips))


def rank(net: SignReader, clips: list[Tensor], groups: dict[int, list[int]], table: Table, alive: np.ndarray,
         times: list[Counter], rng: np.random.Generator, count: int = 256) -> np.ndarray:
    """1 / rank of the own sentence among `count` sentences for one clip of each: likelihood of the best names given the
    motion times their odds in the sentence against any sentence"""
    some = sorted(rng.permutation(sorted(groups))[:count].tolist(), key=lambda s: len(clips[groups[s][0]]))
    lp, n = read(net, [clips[groups[s][0]] for s in some])
    base = np.minimum(table.base, 0.98)
    ratio = np.stack([offer(table, s, alive, times)[0][1:] for s in some])
    p = np.minimum(np.exp(ratio) * base, 0.98)
    absent = np.where(alive, np.log1p(-p) - np.log1p(-base), 0)
    score = match(lp.cpu().numpy().astype(np.float64), n.cpu().numpy(), np.c_[absent.sum(1), ratio - absent])
    return 1 / (1 + (score > np.diag(score)[:, None]).sum(1))


def balance(net: SignReader, clips: list[Tensor], groups: dict[int, list[int]], table: Table, alive: np.ndarray,
            times: list[Counter], apart: int, rng: np.random.Generator, count: int = 768) -> tuple[float, float, float]:
    """price of leaving blank: words of the own sentence found minus words of another sentence found is largest"""
    some = sorted(rng.permutation(sorted(groups))[:count].tolist(), key=lambda s: len(clips[groups[s][0]]))
    words = {s: set(times[s]) - {len(alive) - 1} for s in some}  # without RARE
    other = dict(zip(some, rng.permutation(some).tolist()))
    hit, all_, false, strange = (np.zeros(len(COSTS)) for _ in range(4))
    for a in range(0, len(some), 64):
        part = some[a : a + 64]
        lp, n = read(net, [clips[groups[s][0]] for s in part])
        lp, n = lp.cpu().numpy().astype(np.float64), n.cpu().numpy()
        own, wrong = ([np.stack(q) for q in zip(*(offer(table, s, alive, times) for s in ids))] for ids in (part, [other[s] for s in part]))
        for g, cost in enumerate(COSTS):
            q = lp.copy()
            q[..., 0] -= cost
            for z, s in zip(best_paths(q, n, *own, apart), part):
                hit[g] += len({int(k) - 1 for k in z if k} & words[s])
                all_[g] += len(words[s])
            for z, s in zip(best_paths(q, n, *wrong, apart), part):
                only = words[other[s]] - words[s]
                false[g] += len({int(k) - 1 for k in z if k} & only)
                strange[g] += len(only)
    hit, false = hit / np.maximum(all_, 1), false / np.maximum(strange, 1)
    g = int((hit - false).argmax())
    return COSTS[g], float(hit[g]), float(false[g])


def agree(net: SignReader, clips: list[Tensor], groups: dict[int, list[int]], table: Table, alive: np.ndarray, times: list[Counter],
          old: list[list[int]], cost: float, apart: int, together: Tensor, size: int = 64) -> dict[int, list[int]]:
    """{sentence: names}: every clip proposes a sequence, the one that explains all clips of the sentence best is kept

    together [K,K] collects how much two names light up in the same frames (probabilities under 5 % are left out)"""
    out, todo = {}, sorted(groups, key=lambda s: len(clips[groups[s][0]]))
    while todo:
        part, k = [], 0
        while todo and k < size:
            part.append(todo.pop())
            k += len(groups[part[-1]])
        ids = [(s, i) for s in part for i in groups[s]]
        lp, n = read(net, [clips[i] for _, i in ids])
        q = (lp.exp() * (torch.arange(lp.shape[1], device=lp.device)[None] < n[:, None])[..., None])[..., 1:].flatten(0, 1)
        q = q * (q >= 0.05)
        together += q.T @ q
        lp[..., 0] -= cost
        bonus, most = (np.stack(z) for z in zip(*(offer(table, s, alive, times) for s in part)))
        row = np.array([part.index(s) for s, _ in ids])
        ways = defaultdict(list)
        for (s, _), z in zip(ids, best_paths(lp.cpu().numpy().astype(np.float64), n.cpu().numpy(), bonus[row], most[row], apart)):
            z = tuple(int(x) for x in z if x)
            if z and z not in ways[s]:
                ways[s].append(z)
        for s in part:
            if old[s] and tuple(old[s]) not in ways[s]:
                ways[s].append(tuple(old[s]))
        pairs = [(j, s, z) for j, (s, _) in enumerate(ids) for z in ways[s]]
        if not pairs:
            continue
        j = torch.tensor([p[0] for p in pairs])
        y, m = torch.tensor([x for *_, z in pairs for x in z]), torch.tensor([len(z) for *_, z in pairs])
        fit = -F.ctc_loss(lp[j.to(lp.device)].transpose(0, 1), y.to(lp.device), n.cpu()[j], m, reduction="none")
        score = defaultdict(float)
        for (k, s, z), v in zip(pairs, fit.clamp_min(-1e4).tolist()):
            score[s, z] += v + bonus[row[k]][list(z)].sum()
        for s in part:
            if ways[s]:
                out[s] = list(max(ways[s], key=lambda z: score[s, z]))
    return out


def merge(together: np.ndarray, count: np.ndarray, similar: np.ndarray, alive: np.ndarray, strong: float, weak: float, near: float) -> np.ndarray:
    """row -> row of the more common name that is signed alike, or itself; the last row is RARE and stays

    A name joins another one that lights up at least `strong` times as much as itself in the same frames; `weak` is
    enough if the meanings are near."""
    own = np.diag(together)
    share = together / np.maximum(own, 1e-6)[:, None]
    to, order = np.arange(len(count)), sorted(np.flatnonzero(alive[:-1]), key=lambda v: (count[v], v))
    place = np.full(len(count), -1)
    place[order] = np.arange(len(order))
    for v in order:
        ok = (place > place[v]) & ((share[v] >= strong) | ((share[v] >= weak) & (similar[v] >= near)))
        if ok.any() and own[v] > 0.05:
            to[v] = int(np.where(ok, share[v] + 0.5 * similar[v], -1).argmax())
    for v in reversed(order):  # from the most common name on: follow the chain to its end
        to[v] = to[to[v]]
    return to


def nameless(words: list[str], asks: dict[str, dict[str, float]]) -> list[str]:
    """the words of a sentence that stand behind its RARE signs, in spoken order: never seen, or without a name"""
    return [w for w in words if max(asks.get(w, {RARE: 1.0}).items(), key=lambda q: q[1])[0] == RARE]


def resolve(names: list, words: list[str], asks: dict[str, dict[str, float]], name=lambda x: x, put=lambda x, w: w) -> list:
    """the k-th RARE sign becomes the k-th nameless word of the sentence; one without a word is dropped"""
    behind, out = iter(nameless(words, asks)), []
    for x in names:
        w = next(behind, None) if name(x) == RARE else ""
        if w is not None:
            out.append(put(x, w) if w else x)
    return out


def write_names(clips: list[Tensor], texts: list[str], words: list[list[str]], states: dict[str, np.ndarray], rounds: int = 3,
                folds: int = 3, epochs: int = 16, batch: int = 32, least: int = 5, apart: int = 2, strong: float = 0.6,
                weak: float = 0.3, near: float = 0.35, log=print) -> tuple[list[list[str]], dict[str, dict[str, float]], int]:
    """clips = reader features, words = content words of every clip's sentence in spoken order, states = unit vector of every
    word, apart = smallest distance between the beginnings of two signs in steps of 4 frames; strong, weak, near: see merge
    -> names of the signs of every clip (RARE included), {word: {name: t(name | word)}}, rounds that were worth it
    (0 = the words themselves are the best names)"""
    count = Counter(w for s in words for w in set(s))
    vocab = sorted(count)
    names = [w for w in vocab if count[w] >= least] + [RARE]
    row, col = {w: k for k, w in enumerate(names)}, {w: k for k, w in enumerate(vocab)}
    key, of = np.unique(np.array(texts, dtype=object), return_inverse=True)
    groups = defaultdict(list)
    for i, s in enumerate(of.tolist()):
        groups[s].append(i)
    said = [words[groups[s][0]] for s in range(len(key))]
    X = np.stack([states[w] for w in vocab]).astype(np.float32)
    similar = np.zeros((len(names), len(vocab)), np.float32)
    similar[:-1] = X[[col[w] for w in names[:-1]]] @ X.T
    alike = np.zeros((len(names), len(names)), np.float32)  # similarity of the names among themselves
    alike[:, :-1] = similar[:, [col[w] for w in names[:-1]]]
    own = np.array([row.get(w, len(names) - 1) for w in vocab])
    table = Table(similar, own, [np.array(sorted({col[w] for w in s}), int) for s in said])
    labels = [[row.get(w, len(names) - 1) + 1 for w in s] for s in said]  # 1-based, 0 = blank
    fold = np.random.default_rng(0).permutation(len(key)) % folds
    alive, best, kept = np.ones(len(names), bool), 0.0, None

    def often():
        """in how many clips every name occurs"""
        return np.bincount([k - 1 for s in groups for k in set(labels[s]) for _ in groups[s]], minlength=len(names))

    def teach():
        table.learn([{k - 1 for k in q} for q in labels], np.maximum(often(), 1) / len(clips))

    for r in range(rounds + 1):
        times = [Counter(own[[col[w] for w in s]].tolist()) for s in said]
        teach()
        readers = [train_reader(clips, [labels[s] if folds == 1 or fold[s] != k else [] for s in of], len(names), epochs=epochs, batch=batch, seed=r, log=lambda _: None) for k in range(folds)]
        mine = [{s: groups[s] for s in range(len(key)) if fold[s] == k} for k in range(folds)]
        score = float(np.concatenate([rank(net, clips, g, table, alive, times, np.random.default_rng(100 + k)) for k, (net, g) in enumerate(zip(readers, mine))]).mean())
        log(f"sign names after {r} rounds: {int(alive.sum())} names, {np.mean([len(labels[s]) for s in of]):.2f} per clip; mean reciprocal rank of the own sentence {score:.3f}")
        if score <= best:
            (labels, alive, table.prior), r = kept, r - 1
            break
        best, kept = score, (labels, alive, table.prior.copy())
        if r == rounds:
            break
        new, says, together = {}, [], torch.zeros(len(names), len(names), device=clips[0].device)
        for net, g in zip(readers, mine):
            cost, *found = balance(net, clips, g, table, alive, times, apart, np.random.default_rng(r))
            new.update(agree(net, clips, g, table, alive, times, labels, cost, apart, together))
            says.append(found)
        log("   words of the own sentence found {:.0f} %, of another sentence {:.0f} %".format(*100 * np.mean(says, 0)))
        labels = [new.get(s) or labels[s] for s in range(len(key))]
        n = often()
        alive = n >= least  # names that hardly occur any more are not offered again
        to = merge(together.cpu().numpy(), n, alike, alive, strong, weak, near)
        alive &= to == np.arange(len(names))
        for v in np.flatnonzero(to != np.arange(len(names))):
            table.prior[to[v]] = np.maximum(table.prior[to[v]], table.prior[v])
            alike[to[v]] = np.maximum(alike[to[v]], alike[v])
            alike[:, to[v]] = np.maximum(alike[:, to[v]], alike[:, v])
        own = to[own]
        table.prior[own, np.arange(len(own))] = 0.7
        labels = [[int(to[k - 1]) + 1 for k in q] for q in labels]
        labels = [[k for j, k in enumerate(q) if not j or k != q[j - 1]] for q in labels]
    labels = [[k for k in q if alive[k - 1]] for q in labels]
    teach()
    asks = {}
    for w, k in col.items():
        t = np.where(alive, table.t[:, k], 0)
        if t.max() >= 0.15:
            asks[w] = {names[q]: round(float(t[q]), 3) for q in np.flatnonzero(t >= 0.15)}
    return [[names[k - 1] for k in labels[s]] for s in of], asks, r
