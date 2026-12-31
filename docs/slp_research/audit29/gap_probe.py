"""Can the sentence and its predicted plan tell where the named signs stand and how much unnamed signing lies between them? (CPU, training split only, no glosses)
For every training clip: the plan of a planner that has not seen the sentence, matched in order with the names found in the clip. A matched sign has a
true place; the rest of the plan is wrong; the rest of the clip is a gap. One tenth of the sentences is kept apart.
  filled    every planned sign lasts as long as its name usually does, scaled to fill the clip      (what a plan without gaps can do)
  network   the time line that Residual lays for this plan                                         (what is used now)
  trees     gradient boosting on the plan, the usual lengths and which words of the sentence no planned sign accounts for
Score: distance between the middle of a matched sign and its true middle, in tokens (0.16 s) and as a share of the clip.
usage: gap_probe.py csl [clips for the network=1500]"""
import json
import sys
from collections import defaultdict

import kit
import numpy as np
import torch
from plan_errors import lcs
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

c = sys.argv[1]
many = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
f = json.load(open(f"outputs/sign_residual_flow/plans/{c}.json"))
own, guess = f["train"], f["unseen"]
tr = [x for x in kit.split(c, "train").inputs if x["name"] in own and guess.get(x["text"])]
pack = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
size = {n: len(y) for n, y in zip(pack["names"], pack["y"])}
texts = sorted({x["text"] for x in tr})
away = set(np.random.default_rng(0).permutation(texts)[: len(texts) // 10].tolist())

usual = defaultdict(list)
for x in tr:
    if x["text"] not in away:
        for g, a, e in own[x["name"]]:
            usual[g].append((e - a) * size[x["name"]])
mean_all = np.mean([v for q in usual.values() for v in q])
usual = {g: (sum(v) + 3 * mean_all) / (len(v) + 3) for g, v in usual.items()}
D = lambda g: usual.get(g, mean_all)  # noqa: E731


def cover(text, plan):
    """for every planned sign: where the sentence writes it (searching on from the last one), else -1"""
    at, last = [], 0
    for g in plan:
        k = text.find(g, last)
        k = text.find(g) if k < 0 else k
        at.append(k)
        last = k + len(g) if k >= 0 else last
    return at


rows, there, mid, dur, clip = [], [], [], [], []
fill = []
for u, x in enumerate(tr):
    t, p, q, n = x["text"], guess[x["text"]], own[x["name"]], size[x["name"]]
    names = [g for g, *_ in q]
    hit_p, hit_q = sorted(lcs(names, p)), sorted(lcs(p, names))
    d = np.array([D(g) for g in p])
    e = d.cumsum()
    at = cover(t, p)
    used = np.zeros(len(t), bool)
    for k, g in zip(at, p):
        if k >= 0:
            used[k:k + len(g)] = True
    letter = np.array([ch.isalnum() for ch in t])
    free = (~used & letter).cumsum() if len(t) else np.zeros(1)
    match = dict(zip(hit_p, hit_q))
    for j, g in enumerate(p):
        k = at[j]
        before = free[k] if k >= 0 else np.nan
        rows.append([j, len(p), j / len(p), d[j], (e[j] - d[j] / 2) / e[-1], e[-1], n, n / e[-1], k / max(1, len(t)) if k >= 0 else np.nan, len(t), before, free[-1], (free[-1] - before) if k >= 0 else np.nan, k >= 0, len(g),
                     d[j - 1] if j else 0, d[j + 1] if j + 1 < len(p) else 0, len(names) and np.nan, usual.get(g) is None])
        fill.append((e[j] - d[j] / 2) / e[-1])
        clip.append(u)
        if j in match:
            _, a, b = q[match[j]]
            there.append(1), mid.append((a + b) / 2), dur.append((b - a) * n)
        else:
            there.append(0), mid.append(np.nan), dur.append(np.nan)
X, there, mid, fill, clip = np.array(rows, float), np.array(there), np.array(mid), np.array(fill), np.array(clip)
far = np.array([tr[u]["text"] in away for u in clip])
length = X[:, 6]
print(f"{c}: {len(tr)} clips, {len(X)} planned signs, {there.mean():.3f} of them in the clip; kept apart {far.sum()}", flush=True)
m = there == 1
kw = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
place = HistGradientBoostingRegressor(loss="absolute_error", **kw).fit(X[m & ~far], (mid - fill)[m & ~far])
say = HistGradientBoostingClassifier(**kw).fit(X[~far], there[~far])
print(f"is a planned sign in the clip? AUROC {roc_auc_score(there[far], say.predict_proba(X[far])[:, 1]):.3f}")
T = m & far
err = lambda z: f"{np.abs(z - mid[T]).mean() * 100:.2f} % of the clip, {(np.abs(z - mid[T]) * length[T]).mean():.2f} tokens, further than 3 tokens {(np.abs(z - mid[T]) * length[T] > 3).mean():.3f}"  # noqa: E731
print("filled  ", err(fill[T]))
print("trees   ", err((fill + place.predict(X))[T]), flush=True)

from methods.accord_flow.data import CORPORA  # noqa: E402
from methods.articulator_flow.infer import Generator  # noqa: E402
from methods.articulator_flow.model import layout  # noqa: E402

torch.set_num_threads(10)
g = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", "cpu")
some = [u for u in range(len(tr)) if tr[u]["text"] in away][:many]
line = {}
with torch.no_grad():
    for s in range(0, len(some), 32):
        k = some[s:s + 32]
        text, mask = g.tok.encode_batch([tr[u]["text"] for u in k], device="cpu")
        P = g.book.batch([guess[tr[u]["text"]] for u in k], None, "cpu")
        R = g.net.read(text, mask, torch.full((len(k),), CORPORA[c][1]), P["sign"], P["pieces"], P["item"])
        n = torch.tensor([size[tr[u]["name"]] for u in k])
        a, e = layout(R["log_len"], P["item"], torch.arange(int(n.max()))[None] < n[:, None])
        for w, u in enumerate(k):
            line[u] = (((a + e) / 2)[w, 1 : len(guess[tr[u]["text"]]) + 1] / n[w]).numpy()
start = {u: i for i, u in reversed(list(enumerate(clip)))}
z = np.full(len(X), np.nan)
for u, v in line.items():
    z[start[u]:start[u] + len(v)] = v
T = m & np.isfinite(z)
print(f"on {len(some)} clips kept apart, the same signs for all:")
print("filled  ", err(fill[T]))
print("network ", err(z[T]))
print("trees   ", err((fill + place.predict(X))[T]))
F = np.c_[X, z]
second = HistGradientBoostingRegressor(loss="absolute_error", **kw)
print("best constant 0.5", err(np.full(T.sum(), 0.5)))
