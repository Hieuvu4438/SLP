"""How far is the draft from the best that a sentence allows? CSL-Daily training clips, latents. (CPU)

The same sentence was signed by several people. A perfect deterministic predictor would give their mean, and its error would be the
variance between people: E|a - b|^2 / 2 over pairs of clips of one sentence. Clip b is laid on the time line of a through the
borders of the signs that both have (piecewise linear), because the draft of phase 1 also knows the borders.
The same weights and units as the loss `draft` of train.py (mean motion = about 1).            usage: floor.py [corpus=csl] [pairs=4000]
"""

import json
import sys
from collections import defaultdict

import numpy as np
import torch

part = torch.tensor([1.0] * 32 + [1.5] * 32 + [1.35] * 32 + [1.35] * 32)
part = part / part.mean()


def at(y, t):
    """latents at real-valued token places"""
    t = torch.as_tensor(t, dtype=torch.float32).clamp(0, len(y) - 1)
    k = t.floor().long().clamp(max=len(y) - 2)
    return y[k] + (t - k)[:, None] * (y[k + 1] - y[k])


def common(p, q):
    """longest common subsequence of two plans: pairs of places"""
    n, m = len(p), len(q)
    L = np.zeros((n + 1, m + 1), int)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i, j] = L[i + 1, j + 1] + 1 if p[i][0] == q[j][0] else max(L[i + 1, j], L[i, j + 1])
    i = j = 0
    out = []
    while i < n and j < m:
        if p[i][0] == q[j][0]:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif L[i + 1, j] >= L[i, j + 1]:
            i += 1
        else:
            j += 1
    return out


def warp(a, b, p, q):
    """place in b of every token of a"""
    n, m = len(a), len(b)
    x, y = [0.0], [0.0]
    for i, j in common(p, q):
        for u, v in ((p[i][1] * n, q[j][1] * m), (p[i][2] * n, q[j][2] * m)):
            if u > x[-1] + 1e-6 and v >= y[-1]:
                x.append(u), y.append(v)
    if n > x[-1] + 1e-6:
        x.append(float(n)), y.append(float(m))
    return np.interp(np.arange(n) + 0.5, x, y) - 0.5


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "csl"
    pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    plan = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"]
    Y = [y.float() for y in d["y"]]
    mean = torch.cat(Y).mean(0)
    home = defaultdict(list)
    for i, t in enumerate(d["texts"]):
        home[t].append(i)
    home = [q for q in home.values() if len(q) > 1]
    rng = np.random.default_rng(0)
    rows = defaultdict(list)
    for k in rng.choice(len(home), pairs):
        i, j = rng.choice(home[k], 2, replace=False)
        a, b, p, q = Y[i], Y[j], plan[d["names"][i]], plan[d["names"][j]]
        if len(a) < 3 or len(b) < 3:
            continue
        line = np.linspace(0, len(b) - 1, len(a))
        known = warp(a, b, p, q) if p and q else line
        e = {"mean motion": a - mean, "other person, same total length": a - at(b, line), "other person, same sign borders": a - at(b, known)}
        x = Y[home[rng.integers(len(home))][0]]
        e["other sentence"] = a - at(x, np.linspace(0, len(x) - 1, len(a)))
        for name, v in e.items():
            s = (v.square() * part)
            rows[name].append([float(s.mean()) * len(a), len(a), *[float(s[:, u : u + 32].mean() / part[u]) * len(a) for u in (0, 32, 64, 96)]])
    print(f"{c}: {len(rows['mean motion'])} pairs; mean squared difference per token, weighted as the loss; then trunk+face, arms, left hand, right hand (unweighted)")
    for name, v in rows.items():
        v = np.array(v)
        w = v.sum(0)
        r = w / w[1]
        half = 0.5 if "person" in name else 1.0
        print(f"  {name:36s} {r[0]:.3f}" + (f"  -> variance between people {half * r[0]:.3f}" if half < 1 else "") + "   by stream " + " ".join(f"{half * r[k]:.3f}" for k in (2, 3, 4, 5)))
