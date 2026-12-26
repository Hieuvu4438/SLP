"""Is a word really signed where the aligner puts it? Validation clips, which the reader has not seen. (CPU, diagnosis)

Every clip is aligned once with its own sentence and once with that of a clip of similar length; each window is compared with 8
real training examples of its word and 8 of each of 20 words of similar frequency (geometry as in by_shape.py, chance 4.8 %).
How2Sign: words of the sentence. PHOENIX and CSL: glosses, a positive control (ORACLE, never used by the method).
usage: unseen_windows.py <corpus> [output ...]      the real clips first, then the generated ones
       unseen_windows.py <corpus> windows=<file of ground.py> ...  the real clips with the windows of another aligner
"""

import json
import sys

import numpy as np
import torch
from by_shape import OTHER, feature
from kit import ROOT, Judge, fk_model, joints, pack, split
from parts import outputs
from recog import Reader, batched, collate

from methods.chereme_anchor_flow.ses.reader import ctc_windows

EX, WORDS = 8, 700


def corpus(c, fk, names):
    rng, va = np.random.default_rng(0), split(c, "val")
    n, where, tr = np.array([len(y) for y in va.targets]), {}, split(c, "train")
    if c == "how2sign":
        from h2s_words import words

        st = torch.load(ROOT / "cache/how2sign_wordreader.pt", weights_only=False, map_location="cpu")
        net = Reader(81, len(st["vocab"]), st["width"]).eval()
        net.load_state_dict(st["state"])
        ix = {w: k for k, w in enumerate(st["vocab"])}
        said = [words(q["text"]) for q in va.inputs]
        number = {tr.inputs[k]["name"]: k for k in range(len(tr.inputs))}
        for name, q in json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"].items():
            i = number[name]
            for g, a, e in q:
                a, e = round(a * len(tr.targets[i])), round(e * len(tr.targets[i]))
                if 4 <= e - a <= 80:
                    where.setdefault(g, []).append((i, a, e))
    else:
        net, ix = Judge(c).net["judge"]
        said = [q["gloss"].split() for q in va.inputs]
        for i, w in enumerate(pack(c)["windows"]):
            for g, a, e in w:
                if 4 <= e - a <= 80:
                    where.setdefault(g, []).append((i, a, e))
    where = {g: w for g, w in where.items() if len(w) >= 2 * EX and g in ix}
    seen = [[g for g in q if g in where] for q in said]
    count = {g: sum(g in q for q in seen) for g in where}
    order = sorted(where, key=lambda g: (len(where[g]), g))
    place = {g: k for k, g in enumerate(order)}
    test = [g for g in order if count[g]]
    test = set(test if len(test) <= WORDS else [test[k] for k in rng.choice(len(test), WORDS, replace=False)])
    other = {}
    for g in sorted(test, key=place.get):
        near = [order[k] for k in range(max(0, place[g] - 60), min(len(order), place[g] + 61)) if order[k] != g]
        other[g] = [near[k] for k in rng.choice(len(near), OTHER, replace=False)]
    bank = {}
    for g in sorted(test | {o for q in other.values() for o in q}):
        f = []
        for k in rng.choice(len(where[g]), EX, replace=False):
            i, a, e = where[g][k]
            b, h = joints(fk, torch.from_numpy(np.asarray(tr.targets[i][a:e], np.float32)))
            f.append(feature(b.numpy(), h.numpy(), 0, e - a))
        bank[g] = np.stack(f)
    size = np.array([len([g for g in q if g in ix]) for q in said])
    by = np.lexsort((rng.random(len(n)), size, n // 20))  # neighbours have a similar length
    swap = np.empty(len(n), int)
    swap[by] = np.roll(by, 1)
    print(f"{c}: {len(test)} words", flush=True)
    for name in ("GT", *names):
        z, hits = outputs(c, name, va), {}
        for s in range(0, len(n), 32):
            ids = [i for i in range(s, min(len(n), s + 32)) if i in z]
            y = [np.asarray(z[i], np.float32) for i in ids]
            lp, m = net(*collate([f.float() for f in batched(fk, y)]))
            for q, i in enumerate(ids):
                b, h = (v.numpy() for v in joints(fk, torch.from_numpy(y[q])))
                for label, j in (("own", i), ("other", int(swap[i]))):
                    ref = [g for g in said[j] if g in ix and (label == "own" or g not in said[i])]
                    w = ctc_windows(lp[q, : int(m[q])].float().numpy(), [ix[g] for g in ref], len(y[q])) if ref and int(m[q]) > len(ref) else None
                    for g, (u, v) in zip(ref, w or []):
                        if g in test and 4 <= v - u <= 80:
                            f = feature(b, h, u, v)
                            d = [np.sort(np.sqrt(((bank[o] - f) ** 2).mean(1)))[:3].mean() for o in (g, *other[g])]
                            hits.setdefault(label, {}).setdefault(i, []).append(d[0] < min(d[1:]))
        both = sorted(set(hits["own"]) & set(hits["other"]))
        X = np.array([[sum(hits["own"][i]), len(hits["own"][i]), sum(hits["other"][i]), len(hits["other"][i])] for i in both], float)
        report(name, X)


def stored(c, fk, files):
    """the same comparison for windows that ground.py has written; the examples come from its own training windows"""
    va, tr = split(c, "val"), split(c, "train")
    number = {tr.inputs[k]["name"]: k for k in range(len(tr.inputs))}
    for file in files:
        rng, d, where = np.random.default_rng(0), json.load(open(file)), {}
        for name, q in d["train"].items():
            for g, a, e in q:
                where.setdefault(g, []).append((number[name], a, e))
        where = {g: w for g, w in where.items() if len(w) >= 2 * EX}
        said = {g for q in d["own"] for g, _, _ in q}
        order = sorted(where, key=lambda g: (len(where[g]), g))
        place, test = {g: k for k, g in enumerate(order)}, [g for g in order if g in said]
        test = set(test if len(test) <= WORDS else [test[k] for k in rng.choice(len(test), WORDS, replace=False)])
        other, bank = {}, {}
        for g in sorted(test, key=place.get):
            near = [order[k] for k in range(max(0, place[g] - 60), min(len(order), place[g] + 61)) if order[k] != g]
            other[g] = [near[k] for k in rng.choice(len(near), OTHER, replace=False)]
        cut = lambda y, a, e: feature(*(v.numpy() for v in joints(fk, torch.from_numpy(np.asarray(y[a:e], np.float32)))), 0, e - a)  # noqa: E731
        for g in sorted(test | {o for q in other.values() for o in q}):
            bank[g] = np.stack([cut(tr.targets[i], a, e) for i, a, e in (where[g][k] for k in rng.choice(len(where[g]), EX, replace=False))])
        X = []
        for i, pair in enumerate(zip(d["own"], d["other"])):
            row = []
            for q in pair:
                ok = []
                for g, a, e in q:
                    if g in test and e - a >= 4:
                        f = cut(va.targets[i], a, e)
                        v = [np.sort(np.sqrt(((bank[o] - f) ** 2).mean(1)))[:3].mean() for o in (g, *other[g])]
                        ok.append(v[0] < min(v[1:]))
                row += [sum(ok), len(ok)]
            if row[1] and row[3]:
                X.append(row)
        report(file.split("/")[-1], np.array(X, float))


def report(name, X):
    rate, k = X.sum(0), np.random.default_rng(0).integers(0, len(X), (2000, len(X)))
    t = X[k].sum(1)
    gap = 100 * (t[:, 0] / t[:, 1] - t[:, 2] / t[:, 3])
    own, else_ = 100 * rate[0] / rate[1], 100 * rate[2] / rate[3]
    print(f"  {name:34s} own sentence {own:5.1f} % | another sentence {else_:4.1f} % | difference {own - else_:+5.1f} [{np.percentile(gap, 2.5):+.1f}, {np.percentile(gap, 97.5):+.1f}] | {int(rate[1])} windows, {len(X)} clips", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    skeleton = fk_model("cpu")
    with torch.no_grad():
        files = [a[8:] for a in sys.argv[2:] if a.startswith("windows=")]
        if files:
            stored(sys.argv[1], skeleton, files)
        else:
            corpus(sys.argv[1], skeleton, sys.argv[2:])
