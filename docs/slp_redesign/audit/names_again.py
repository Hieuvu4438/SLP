"""One more round of naming in which the planner is the model of the sentence. (GPU)

names.py reads every clip with log p(names | motion) + log p(v | sentence) / p(v), where p(v | sentence) comes from a table
word -> sign that knows no context. The planners that have not seen a sentence know better which signs it asks for: here
p(v | sentence) = way * (share of the drawn plans with v) + (1 - way) * (table).
    step 1  the readers of the last round are trained again on the names of the run
    step 2  every clip is read with each `way`; glosses only print how good the names are
    step 3  one planner per set of names learns from all training sentences and is judged on the validation split by the
            glosses that its names stand for
usage: names_again.py <corpus> <experiment> <way> [<way> ...] [--plan <way>,<way>] [--try <clips>]    needs plan_decode.py first
--plan -1 = the names of the run
"""

import json
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from kit import ROOT, pack, split
from plan_check import distance
from redecode import newest
from selfgloss import check, ties
from word_align import features

from methods.plan_render_refine.content import content_words
from methods.plan_render_refine.names import RARE, Table, agree, balance, rank, resolve
from methods.plan_render_refine.planner import LANGUAGE, Planner, fit, plan
from methods.plan_render_refine.sentence import Sentences
from methods.plan_render_refine.signs import train_reader


class Both(Table):
    """the table, or the drawn plans, or a mean of both"""

    way, drawn = 0.0, None  # drawn [sentences, names]

    def bonus(self, s):
        b = super().bonus(s)
        if not self.way:
            return b
        p = np.minimum(np.exp(b) * self.base, 0.98)
        return np.log(np.maximum((1 - self.way) * p + self.way * self.drawn[s], 0.02 * self.base) / self.base)


def main(c, experiment, *ways):
    opt = {z: ways[k + 1] for k, z in enumerate(ways) if z.startswith("--")}
    ways = ways[: next((k for k, z in enumerate(ways) if z.startswith("--")), len(ways))]
    plans, few = [float(z) for z in opt.get("--plan", "").split(",") if z], int(opt.get("--try", 0))
    dev, run = "cuda" if torch.cuda.is_available() else "cpu", newest(experiment)
    lang, t0 = LANGUAGE[c], time.time()
    d = torch.load(run / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    asks, names = d["asks"], [g for g in d["planner_signs"] if g != RARE] + [RARE]
    row = {g: k for k, g in enumerate(names)}
    tr, named = split(c, "train"), json.loads((run / "signs.json").read_text())
    rows = [tr.inputs[i] for i in range(few or len(tr.inputs))]
    texts, gloss = [r["text"] for r in rows], [r.get("gloss", "").split() for r in rows]
    key, of = np.unique(np.array(texts, dtype=object), return_inverse=True)
    groups = defaultdict(list)
    for i, s in enumerate(of.tolist()):
        groups[s].append(i)
    said = [content_words(t, lang) for t in key]
    vocab = sorted({w for q in said for w in q})
    col = {w: k for k, w in enumerate(vocab)}
    vec = Sentences("facebook/mbart-large-cc25", lang, dev).vectors(texts)
    X = np.stack([vec[w] for w in vocab]).astype(np.float32)
    similar = np.zeros((len(names), len(vocab)), np.float32)
    have = [k for k, g in enumerate(names) if g in col]
    similar[have] = X[[col[names[k]] for k in have]] @ X.T
    best = {w: max(q, key=q.get) for w, q in asks.items()}
    own = np.array([row.get(best.get(w, w), len(names) - 1) for w in vocab])
    table = Both(similar, own, [np.array(sorted({col[w] for w in q}), int) for q in said])
    labels = []
    for s in range(len(key)):
        q = [row.get(g, len(names) - 1) + 1 for g, _, _ in named[rows[groups[s][0]]["name"]]]
        labels.append([k for j, k in enumerate(q) if not j or k != q[j - 1]])
    often = np.bincount([k - 1 for s in groups for k in set(labels[s]) for _ in groups[s]], minlength=len(names))
    table.learn([{k - 1 for k in q} for q in labels], np.maximum(often, 1) / len(rows))
    drawn = json.loads((ROOT / "plan" / f"{c}_{experiment}_drawn_train.json").read_text())
    table.drawn = np.zeros((len(key), len(names)), np.float32)
    for s, t in enumerate(key):
        for q in drawn.get(t, []):
            for g in set(q):
                table.drawn[s, row[g]] += 1 / len(drawn[t])
    print(f"{len(key)} sentences, {sum(t in drawn for t in key)} with drawn plans, {len(names)} names, {np.mean([len(q) for q in labels]):.2f} per sentence", flush=True)
    ft = features(c, "train", pack(c))[: len(rows)]
    alive, folds = np.ones(len(names), bool), 3
    times = [Counter(own[[col[w] for w in q]].tolist()) for q in said]
    fold = np.random.default_rng(0).permutation(len(key)) % folds
    readers = [train_reader(ft, [labels[s] if fold[s] != k else [] for s in of], len(names), epochs=1 if few else 16, batch=32, seed=5, log=lambda _: None) for k in range(folds)]
    mine = [{s: groups[s] for s in range(len(key)) if fold[s] == k} for k in range(folds)]
    print(f"readers: {(time.time() - t0) / 60:.1f} min", flush=True)

    def word(L):
        return [[names[k - 1] for k in L[s]] for s in of]

    print("names of the run:", check([resolve(q, said[s], asks) for q, s in zip(word(labels), of)], gloss), flush=True)
    sets = {-1.0: labels}
    for way in map(float, ways):
        table.way, new, says = way, {}, []
        mrr = float(np.concatenate([rank(net, ft, g, table, alive, times, np.random.default_rng(100 + k)) for k, (net, g) in enumerate(zip(readers, mine))]).mean())
        for net, g in zip(readers, mine):
            cost, *found = balance(net, ft, g, table, alive, times, 2, np.random.default_rng(7))
            new.update(agree(net, ft, g, table, alive, times, labels, cost, 2, torch.zeros(len(names), len(names), device=dev)))
            says.append((cost, *found))
        q = [new.get(s) or labels[s] for s in range(len(key))]
        sets[way] = q = [[k for j, k in enumerate(z) if not j or k != z[j - 1]] for z in q]
        print(f"way {way}: clips recognised {mrr:.3f}, cost / own words / words of others {np.mean(says, 0).round(3).tolist()}, {np.mean([len(z) for z in q]):.2f} names |",
              check([resolve(z, said[s], asks) for z, s in zip(word(q), of)], gloss), f"| {(time.time() - t0) / 60:.1f} min", flush=True)
    del readers
    torch.cuda.empty_cache()
    va = split(c)
    new = sorted({va.inputs[i]["text"] for i in range(few or len(va.inputs))})
    G = [va.inputs[i]["gloss"].split() for i in range(few or len(va.inputs))]
    for way in plans:
        q = [[names[k - 1] for k in z] for z in sets[way]]
        torch.manual_seed(0)
        net = Planner("facebook/mbart-large-cc25", lang, sorted({g for z in q for g in z})).to(dev)
        fit(net, [(t, z) for t, z in zip(key, q) if z], seed=0, epochs=1 if few else 12)
        P = dict(zip(new, plan([net], new)))
        tie = ties([resolve(z, said[s], asks) for z, s in zip(word(sets[way]), of)], gloss)
        Z = [resolve(P[va.inputs[i]["text"]][0], content_words(va.inputs[i]["text"], lang), asks) for i in range(len(G))]
        Z = [[tie[g] for g in z if g in tie] for z in Z]
        hit, a, b = (sum(v) for v in zip(*((len(set(z) & set(g)), len(set(g)), len(set(z))) for z, g in zip(Z, G))))
        err = sum(distance(z, g) for z, g in zip(Z, G)) / sum(map(len, G))
        print(f"planner on names {way}: {b / len(G):.2f} signs per clip, validation gloss reached {100 * hit / a:.1f} right {100 * hit / b:.1f} F1 {200 * hit / (a + b):.1f} WER {100 * err:.1f} | {(time.time() - t0) / 60:.1f} min", flush=True)
        del net
        torch.cuda.empty_cache()
    if few:
        return
    (ROOT / "plan" / f"{c}_{experiment}_names_again.json").write_text(json.dumps({str(w): {t: [names[k - 1] for k in z] for t, z in zip(key, q)} for w, q in sets.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
