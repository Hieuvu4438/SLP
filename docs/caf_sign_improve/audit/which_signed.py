"""Can the sentence tell which of its words the signer will really sign? (CPU, training clips only)

z of a word use = evidence from a grounding network that has not seen the clip. Held-out videos (20 %): how much of its variance is
explained by the word alone, by the word and its sentence, and - not usable, it needs the clip - by the clip's own mean.
usage: which_signed.py <corpus> <plans.json> <evidence.json>
"""

import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

c, plans, evidence = sys.argv[1:4]
own, ev = json.load(open(plans))["train"], json.load(open(evidence))


def video(n):
    return n[:11] if c == "how2sign" else n.rsplit("-", 1)[0]


vids = sorted({video(n) for n in own})
held = {v for v in vids if np.random.default_rng(sum(ord(x) * 131**k for k, x in enumerate(v)) % 2**32).random() < 0.2}
rows = []  # word, z, place, words, seen before, clip, held
for k, (n, q) in enumerate((n, q) for n, q in own.items() if n in ev):
    use = [(w, z) for (w, *_), z in zip(q, ev[n], strict=True) if not w.startswith("<")]
    seen = set()
    for i, (w, z) in enumerate(use):
        rows.append((w, z, i, len(use), w in seen, k, video(n) in held))
        seen.add(w)
W, Z, at, N, S, K, H = (np.array(x) for x in zip(*rows))
print(f"{len(Z)} uses, {H.mean():.2f} held out; mean z {Z.mean():.2f}, sd {Z.std():.2f}, share z<1 {np.mean(Z < 1):.2f}, z>2 {np.mean(Z > 2):.2f}")
_, w = np.unique(W, return_inverse=True)
base = Z[~H].mean()
cnt = np.bincount(w[~H], minlength=w.max() + 1)
tot = np.bincount(w[~H], Z[~H] - base, minlength=w.max() + 1)
word = base + tot / (cnt + 5.0)  # shrunk to the mean
loo = base + (tot[w] - np.where(H, 0, Z - base)) / (cnt[w] - ~H + 5.0)  # for training rows: without the use itself
clip = np.bincount(K, Z)[K] - Z
others = clip / np.maximum(N - 1, 1)
total = np.bincount(K, loo)
prev = np.where(np.r_[True, K[1:] == K[:-1]] & (at > 0), np.r_[base, loo[:-1]], base)
nxt = np.where(np.r_[K[1:] == K[:-1], False], np.r_[loo[1:], base], base)
X = np.c_[loo, np.log1p(cnt[w]), at, N, at / N, S, prev, nxt, (total[K] - loo) / np.maximum(N - 1, 1), [len(x) for x in W]]
r2 = lambda p: 1 - np.mean((Z[H] - p) ** 2) / np.mean((Z[H] - base) ** 2)  # noqa: E731
m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X[~H], Z[~H])
o = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(np.c_[X, others][~H], Z[~H])
for name, p in (("word alone", loo[H]), ("word and sentence", m.predict(X[H])), ("+ the other words of the clip (needs the clip)", o.predict(np.c_[X, others][H]))):
    print(f"{name:46s} R2 {r2(p):.3f}  AUC for z>2 {roc_auc_score(Z[H] > 2, p):.3f}")
