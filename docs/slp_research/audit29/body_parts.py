"""What is the Body cost made of, and by what do the rivals differ? (CPU, validation)

For every system: cost, length against the real clips, cost when the output is brought to the true length, and the cost split by an ORACLE that gives
every clip the mean position of its joints ("posture": where neck, shoulders, head and arms are on average; not a rule for a system).
usage: body_parts.py <corpus> <system> ...
"""
import sys

import numpy as np
from fast import body_hands, pairs
from kin import load

c, names = sys.argv[1], sys.argv[2:]
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
J = ["pts%d" % k for k in range(b.shape[1])]
for n in names:
    p, x, y, own = load(c, n)
    k = np.array([at[int(i)] for i in own])
    s = body_hands(pairs(x, y, p, b, h, o, np.arange(len(own)), k))
    L, T = np.diff(p), np.diff(o)[k]
    X, Y, off = [], [], [0]
    M, N = [], []
    for u, v in enumerate(k):
        a, e = p[u], p[u + 1]
        t = np.linspace(0, e - a - 1, T[u]).round().astype(int)
        X.append(x[a:e][t]); Y.append(y[a:e][t]); off.append(off[-1] + T[u])
        shift = b[o[v]:o[v + 1]].mean(0) - x[a:e].mean(0)
        M.append(x[a:e] + shift)
    r = body_hands(pairs(np.concatenate(X), np.concatenate(Y), np.array(off), b, h, o, np.arange(len(own)), k))
    q = body_hands(pairs(np.concatenate(M).astype(np.float32), y, p, b, h, o, np.arange(len(own)), k))
    amp = np.mean([np.linalg.norm(x[p[u]:p[u + 1], 5:7].std(0), axis=-1).mean() / max(1e-6, np.linalg.norm(b[o[v]:o[v + 1], 5:7].std(0), axis=-1).mean()) for u, v in enumerate(k)])
    print(f"{c} {n:22s} {len(own)} clips  Body {s[:, 0].mean():.3f} Hands {s[:, 1].mean():.3f} | length {L.sum() / T.sum():.3f}, median ratio {np.median(L / T):.3f} | at true length {r[:, 0].mean():.3f} {r[:, 1].mean():.3f} | posture given {q[:, 0].mean():.3f} | amplitude {amp:.2f}", flush=True)
