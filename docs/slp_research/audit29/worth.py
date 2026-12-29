"""How much of DTW-JPE depends on the sentence? (CPU, validation; oracle rows only for diagnosis)

For every clip the official Body and Hands cost of
  own      the output for its sentence
  other    the output of the same system for another sentence of nearly the same length, evenly resampled to the length of `own` (mean of K)
  humans   the real clip of another signer for the same sentence, where validation has one
  wrong    a real clip of another sentence, resampled to the true length (mean of K)
"The sentence is worth" = other - own. usage: worth.py <corpus> <K> <system> ...
"""
import collections
import sys

import kit
import numpy as np
from joblib import Parallel, delayed
from kin import load

from slp.evaluation.metrics import dtw_cost


def fit(x, n):
    return x[np.rint(np.linspace(0, len(x) - 1, n)).astype(int)]


def score(gb, gh, rb, rh):
    g, r = gb.reshape(len(gb), 12, 3).astype(np.float64), rb.astype(np.float64)
    body = dtw_cost(np.sqrt(((g[:, None] - r[None]) ** 2).sum(-1)).mean(-1))[0]
    hand = [dtw_cost(np.sqrt(((gh[:, None, s].astype(np.float64) - rh[None, :, s]) ** 2).sum(-1)).mean(-1))[0] for s in (0, 1)]
    return body, *hand


if __name__ == "__main__":
    c, K, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    va = kit.split(c)
    text = [x["text"] for x in va.inputs]
    o, b, h, ids = load(c, "GT")
    real = {int(i): (b[o[u]:o[u + 1]], h[o[u]:o[u + 1]]) for u, i in enumerate(ids)}
    rng = np.random.default_rng(0)
    order = sorted(real, key=lambda i: len(real[i][0]))
    place = {i: k for k, i in enumerate(order)}

    def others(i):
        k = place[i]
        near = [j for j in order[max(0, k - 25):k + 26] if text[j] != text[i]]
        return rng.permutation(near)[:K].tolist()

    O = {i: others(i) for i in real}
    ci = lambda v: 1.96 * np.std(v) / np.sqrt(len(v))  # noqa: E731
    wrong = np.array(Parallel(12)(delayed(score)(fit(real[j][0], len(real[i][0])), fit(real[j][1], len(real[i][0])), *real[i]) for i in order for j in O[i])).reshape(len(order), K, 3).mean(1)
    print(f"{c}: {len(order)} clips. A real clip of another sentence: Body {wrong[:, 0].mean():.3f} Hands {wrong[:, 1:].mean():.3f} (L {wrong[:, 1].mean():.2f} R {wrong[:, 2].mean():.2f})")
    by = collections.defaultdict(list)
    for i in order:
        by[text[i]].append(i)
    two = [(i, j) for v in by.values() if len(v) > 1 for i in v for j in v if i != j]
    if two:
        H = np.array(Parallel(12)(delayed(score)(*real[j], *real[i]) for i, j in two))
        same = sorted({i for i, _ in two})
        print(f"   on {len(same)} clips with a second real clip: second person Body {H[:, 0].mean():.3f} Hands {H[:, 1:].mean():.3f}; wrong sentence {wrong[[place[i] for i in same], 0].mean():.3f} / {wrong[[place[i] for i in same], 1:].mean():.3f}")
    for n in names:
        p, x, y, own = load(c, n)
        P = {int(i): (x[p[u]:p[u + 1]], y[p[u]:p[u + 1]]) for u, i in enumerate(own)}
        use = [i for i in order if i in P]
        A = np.array(Parallel(12)(delayed(score)(*P[i], *real[i]) for i in use))
        B = np.array(Parallel(12)(delayed(score)(fit(P[j][0], len(P[i][0])), fit(P[j][1], len(P[i][0])), *real[i]) for i in use for j in O[i])).reshape(len(use), K, 3).mean(1)
        d = np.c_[B[:, 0] - A[:, 0], B[:, 1:].mean(1) - A[:, 1:].mean(1)]
        print(f"   {n:24s} own {A[:, 0].mean():.3f} / {A[:, 1:].mean():.3f} (L {A[:, 1].mean():.2f} R {A[:, 2].mean():.2f}) | other sentence {B[:, 0].mean():.3f} / {B[:, 1:].mean():.3f} (L {B[:, 1].mean():.2f} R {B[:, 2].mean():.2f}) | the sentence is worth {d[:, 0].mean():.3f}+-{ci(d[:, 0]):.3f} / {d[:, 1].mean():.3f}+-{ci(d[:, 1]):.3f}", flush=True)
        if two:
            q = [use.index(i) for i in same if i in P]
            print(f"      on the clips with a second person: {A[q, 0].mean():.3f} / {A[q, 1:].mean():.3f}")
