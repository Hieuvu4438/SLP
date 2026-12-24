"""Concatenative baseline: real sign clips from TRAIN placed in a given gloss order (no network).

usage: stitch.py <corpus> [plan.json]     plan = {clip index: [gloss, ...]}; default is the reference gloss order
unit     one real rendition per sign, picked so that neighbours join smoothly (unit selection)
random   one random rendition per sign
mean     phase-wise average of all renditions of the sign (signer average)
Signs are scaled so that every clip has the length predicted from text by V23.
"""

import collections
import json
import sys

import numpy as np
from kit import Scorer, frames, pack, save

c = sys.argv[1]
plan = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
tag = sys.argv[3] if len(sys.argv) > 3 else "gt"
S = Scorer(c)
D = pack(c)
X, off = D["X"].numpy(), D["off"]
P = 24
rng = np.random.default_rng(0)


def grid(x, n):
    t = np.linspace(0, len(x) - 1, n)
    a = np.floor(t).astype(int)
    b = np.minimum(a + 1, len(x) - 1)
    return x[a] + (t - a)[:, None] * (x[b] - x[a])


bank = collections.defaultdict(list)
for i, w in enumerate(D["windows"]):
    for g, a, b in w:
        if b - a >= 4:
            bank[g].append((off[i] + a, off[i] + b, off[i], off[i + 1]))
med = {g: float(np.median([b - a for a, b, *_ in v])) for g, v in bank.items()}
clip = {g: [v[k] for k in rng.permutation(len(v))[:60]] for g, v in bank.items()}
tab = {g: np.stack([grid(X[a:b], P) for a, b, *_ in v]) for g, v in clip.items()}
mean = {g: t.mean(0) for g, t in tab.items()}
# distance of each rendition to the sign mean, in units of the pooled spread
spread = np.sqrt(np.mean([t.var(0).mean(0) for t in tab.values() if len(t) >= 8], 0)) + 1e-3
off_c = {g: np.sqrt((((t - mean[g]) / spread)[:, :, :120] ** 2).mean((1, 2))) for g, t in tab.items()}
total = frames(c)
order = [plan[str(i)] if plan else g for i, g in enumerate(S.gloss)]
print("signs without a rendition", np.mean([g not in tab for o in order for g in o]).round(4))


def join(parts, n):
    """Concatenate with a cross-fade of up to 3 frames on each side"""
    out = np.concatenate([p[m : len(p) - m] if m else p for p, m in parts])
    e = np.cumsum([len(p) - 2 * m for p, m in parts])[:-1]
    for k, q in enumerate(e):
        (p, m), (r, s) = parts[k], parts[k + 1]
        m = min(m, s, 3)
        for u in range(-m, m):
            if 0 <= q + u < len(out) and 0 <= len(p) - parts[k][1] + u < len(p) and 0 <= s + u < len(r):
                w = (u + m + 0.5) / (2 * m)
                out[q + u] = (1 - w) * p[len(p) - parts[k][1] + u] + w * r[s + u]
    return grid(out, n)


def cut(g, k, n):
    """rendition k of sign g resampled to n frames, plus 3 frames of real context on both sides"""
    a, b, lo, hi = clip[g][k]
    r = (b - a) / n
    t = np.clip(a + (np.arange(-3, n + 3) + 0.5) * r - 0.5, lo, hi - 1)
    f = np.floor(t).astype(int)
    h = np.minimum(f + 1, hi - 1)
    return X[f] + (t - f)[:, None] * (X[h] - X[f])


def build(how):
    out = []
    for i, o in enumerate(order):
        o = [g for g in o if g in tab] or [max(med, key=lambda g: len(bank[g]))]
        d = np.array([med[g] for g in o])
        d = np.maximum(4, np.round(d * total[i] / d.sum())).astype(int)
        if how == "mean":
            t = np.concatenate([grid(mean[g], n) for g, n in zip(o, d)])
            k = np.array([0.25, 0.5, 0.25])
            t = np.stack([np.convolve(np.pad(z, 1, "edge"), k, "valid") for z in t.T], 1)
            out.append(grid(t, total[i]))
            continue
        if how == "random":
            ks = [int(rng.integers(len(tab[g]))) for g in o]
        else:
            cost, back = off_c[o[0]] ** 2, []
            for g, h in zip(o[:-1], o[1:]):
                j = (((tab[g][:, None, -1] - tab[h][None, :, 0]) / spread)[..., :120] ** 2).mean(-1)
                m = cost[:, None] + 0.5 * j + off_c[h][None] ** 2
                back.append(m.argmin(0))
                cost = m.min(0)
            ks = [int(cost.argmin())]
            for b in back[::-1]:
                ks.append(int(b[ks[-1]]))
            ks = ks[::-1]
        out.append(join([(cut(g, k, n), 3) for g, k, n in zip(o, ks, d)], total[i]))
    return out


for how in ("unit", "random", "mean"):
    p = build(how)
    save(f"{c}_stitch_{tag}_{how}", p)
    S(f"stitch_{tag}_{how}", p)
