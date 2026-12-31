"""How does the error fall as the plan gets better? One renderer, three plans of every CSL validation sentence: own planner, planner taught by real glosses, the real one. (CPU)"""
import json
import sys
from collections import Counter

import kit
import numpy as np
from fast import body_hands, pairs
from kin import load

va = kit.split("csl")
L = lambda f: (lambda d: d["val"] if isinstance(d, dict) else d)(json.load(open(f"outputs/caf_improve/plans/{f}.json")))  # noqa: E731
P = dict(own=L("csl"), gloss=L("csl_glossplan"), oracle=L("csl_oracle"))
S = dict(own="caf:anchor_residual", gloss="caf:anchor_residual_glossplan", oracle="caf:anchor_residual_oracle")
o, b, h, ids = load("csl", "GT")
f1 = lambda x, y: 2 * sum((Counter(x) & Counter(y)).values()) / max(1, len(x) + len(y))  # noqa: E731


def lev(x, y):
    d = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        e, d[0] = d[0], i
        for j, c in enumerate(y, 1):
            e, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, e + (a != c))
    return d[-1]


J, F, W, n = {}, {}, {}, np.arange(len(ids))
for k in P:
    p, x, y, own = load("csl", S[k])
    assert list(own) == list(ids)
    J[k] = body_hands(pairs(x, y, p, b, h, o, n, n))
    F[k] = np.array([f1(P[k][i], P["oracle"][i]) for i in ids])
    W[k] = np.array([lev(P[k][i], P["oracle"][i]) / max(1, len(P["oracle"][i])) for i in ids])
    print(f"{k:7s} F1 {F[k].mean():.3f}  WER {W[k].mean():.3f}  signs {np.mean([len(P[k][i]) for i in ids]):.2f}  length {p[-1] / o[-1]:.3f}  Body {J[k][:, 0].mean():.3f}  Hands {J[k][:, 1].mean():.3f}")
T = np.diff(o)
print("gain over the own plan by how right the plan is (WER to the real one)")
for k in ("own", "gloss"):
    for lo, hi in ((-.01, .001), (.001, .2), (.2, .35), (.35, .5), (.5, .7), (.7, 1), (1, 9)):
        m = (W[k] > lo) & (W[k] <= hi)
        if m.sum() > 9:
            print(f"  {k:6s} WER {max(lo, 0):.2f}-{hi:.2f}: {m.sum():4d} clips, {T[m].mean():.0f} frames | error above the oracle's Body {(J[k] - J['oracle'])[m, 0].mean():+.3f}  Hands {(J[k] - J['oracle'])[m, 1].mean():+.3f} | oracle {J['oracle'][m].mean(0).round(2)}")
d = J["gloss"] - J["own"]
q = W["gloss"] - W["own"]
for lo, hi in ((-9, -.6), (-.6, -.3), (-.3, -.1), (-.1, .1), (.1, .4), (.4, 9)):
    m = (q > lo) & (q <= hi)
    print(f"  WER of gloss plan minus own {lo:+.1f}..{hi:+.1f}: {m.sum():4d} clips  Body {d[m, 0].mean():+.3f}  Hands {d[m, 1].mean():+.3f}")
