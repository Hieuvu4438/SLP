"""Does Uni-Sign understand a spliced sign, or remember the clip that it came from? A test of the measure, not a method. (CPU)

Validation sentences of How2Sign are put together from one real use of every word, straight lines between the cores. The use comes from
  seen1, seen2     training clips (Uni-Sign has learnt them), two draws
  new1, new2       validation clips of OTHER videos (it has not), two draws
  none             the uses of new1 that belong to another sentence: no content
Both kinds are linked by one network of ground.py that has seen neither (folds=); the CTC reader has seen the training clips and is not used.
Only words that have a use of both kinds are signed. Main reading: clips with at least 3 such words.
usage: mem_test.py make <tag>      writes outputs/caf_improve/pred/how2sign_bare_mem_<kind>.npz and the number of words of every clip
       mem_test.py read            after bt_choice.py how2sign GT caf:bare_mem_seen1 caf:bare_mem_seen2 caf:bare_mem_new1 caf:bare_mem_new2 caf:bare_mem_none
"""

import sys

import numpy as np
import torch
from ground import OUT
from kit import split
from link import place

HALF, KINDS = 6, ("seen1", "seen2", "new1", "new2", "none")
va = split("how2sign")
video = [va.inputs[i]["name"][:11] for i in range(len(va.inputs))]
COUNT = OUT / "mem_words.npy"


def centres(q):
    g, n, a, _ = q
    if not len(g):
        return []
    E = a.astype(np.float32)
    E = np.stack([np.convolve(np.pad(e, 1, "edge"), np.ones(3) / 3, "valid") for e in E - E.mean(1, keepdims=True)]) / E.std(1).mean()
    return [(w, min(n - 1, round((t + 0.5) * 4))) for w, t in zip(g, place(E, 99.0, 4.0))]


def splice(cores, n):
    """[frames, 133] cores in the middle of equal slots, straight lines between them"""
    slot = n / len(cores)
    at, x = [], []
    for k, y in enumerate(cores):
        m = min(len(y), max(1, int(slot)))
        y = y[(len(y) - m) // 2 :][:m]
        s = min(max(0, round((k + 0.5) * slot - m / 2)), n - m)
        at += range(s, s + m)
        x.append(y)
    at, x = np.array(at), np.concatenate(x)
    keep = np.r_[True, np.diff(at) > 0]
    return np.stack([np.interp(np.arange(n), at[keep], v) for v in x[keep].T], 1).astype(np.float32)


def make(tag):
    tr, d = split("how2sign", "train"), torch.load(OUT / f"how2sign_{tag}_curves.pt", weights_only=False)
    number, rng = {tr.inputs[k]["name"]: k for k in range(len(tr.inputs))}, np.random.default_rng(0)
    old, new = {}, {}
    for name, q in zip(d["names"], d["train"]):
        for w, t in centres(q):
            old.setdefault(w, []).append((number[name], t))
    own = [centres(q) for q in d["own"]]
    for i, q in enumerate(own):
        for w, t in q:
            new.setdefault(w, []).append((i, t))
    cut = lambda data, u: np.asarray(data.targets[u[0]], np.float32)[max(0, u[1] - HALF) : u[1] + HALF + 1]  # noqa: E731
    draw = lambda pool: pool[rng.integers(len(pool))]  # noqa: E731
    out, said = {k: {} for k in KINDS}, []
    for i, q in enumerate(own):
        words = [w for w, _ in q if w in old and any(video[j] != video[i] for j, _ in new[w])]
        said.append(words)
        for k in ("seen1", "seen2"):
            out[k][i] = [cut(tr, draw(old[w])) for w in words]
        for k in ("new1", "new2"):
            out[k][i] = [cut(va, draw([u for u in new[w] if video[u[0]] != video[i]])) for w in words]
    some = [i for i in range(len(own)) if said[i]]
    for i in range(len(own)):
        j = next(j for j in rng.permutation(some).tolist() if video[j] != video[i] and not set(said[j]) & set(said[i]))
        out["none"][i] = [out["new1"][j][k % len(said[j])] for k in range(len(said[i]))]
    for k, z in out.items():
        rest = np.asarray(va.targets[0], np.float32)[:1]  # nothing to sign: one still pose, the same for every kind
        np.savez(f"outputs/caf_improve/pred/how2sign_bare_mem_{k}.npz", **{str(i): splice(y or [rest], len(va.targets[i])) for i, y in z.items()})
    n = np.array([len(q) for q in said])
    np.save(COUNT, n)
    print(f"{len(d['names'])} training clips; words with both kinds of use in a clip {np.percentile(n, [10, 50, 90])}; clips with 3 or more {(n >= 3).sum()} of {len(n)}")
    print("uses to draw from, median over the signed words: seen", np.median([len(old[w]) for q in said for w in q]), "new", np.median([len(new[w]) for q in said for w in q]))


def read():
    rng, by, sets = np.random.default_rng(0), {}, []  # the groups of bt_choice.py
    text = [va.inputs[i]["text"] for i in range(len(va.inputs))]
    for i in rng.permutation(len(text)).tolist():
        by.setdefault(video[i], []).append(i)
    for g in by.values():
        while g:
            now, rest, seen = [], [], set()
            for i in g:
                (now if len(now) < 8 and text[i] not in seen else rest).append(i)
                seen |= {text[now[-1]]} if now else set()
            if len(now) >= 4:
                sets.append(now)
            g = rest if len(now) >= 4 else []
    ranks, n = np.load("outputs/caf_improve/report/bt_choice_how2sign.npz"), np.load(COUNT)
    ids = np.concatenate(sets)
    group = np.repeat(np.arange(len(sets)), [len(g) for g in sets])
    for least in (3, 1, 5):
        use = n[ids] >= least
        r = {k: 1 / ranks[f"caf:bare_mem_{k}"][use] for k in KINDS}
        A, B, N = (r["seen1"] + r["seen2"]) / 2, (r["new1"] + r["new2"]) / 2, r["none"]
        g = group[use]
        part = lambda k: (A[k].mean() - B[k].mean()) / (A[k].mean() - N[k].mean())  # noqa: E731
        where, boot = [np.flatnonzero(g == q) for q in np.unique(g)], np.random.default_rng(1)
        k = [np.concatenate([where[q] for q in boot.integers(0, len(where), len(where))]) for _ in range(2000)]
        s = np.array([[A[q].mean() - B[q].mean(), B[q].mean() - N[q].mean(), part(q)] for q in k])
        lo, hi = np.percentile(s, [2.5, 97.5], axis=0)
        print(f"{least}+ words, {use.sum()} clips: seen {A.mean():.3f} new {B.mean():.3f} none {N.mean():.3f} | seen - new {A.mean() - B.mean():+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]"
              f" | new - none {B.mean() - N.mean():+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] | memory {100 * part(slice(None)):.0f} % [{100 * lo[2]:.0f}, {100 * hi[2]:.0f}]")


if __name__ == "__main__":
    make(sys.argv[2]) if sys.argv[1] == "make" else read()
