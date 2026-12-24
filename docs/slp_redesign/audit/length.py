"""Clip length from text, so that the new method does not depend on V23's length predictor.

Frozen mBART states (mean over tokens) and token / word counts -> log length: ridge regression, strength by 5-fold
cross-validation on the training split. Lengths are clamped to the 1-99 % range of the training clips.
usage: length.py <corpus> [...]       writes plan/<corpus>_length.json and prints the error next to V23's
"""

import json
import sys

import numpy as np
import torch
from kit import ROOT, frames, pack
from t2m import Encoder


def features(c, name):
    f = ROOT / "cache" / f"{c}_{name}_textmean.npy"
    t = pack(c, name)["texts"]
    if not f.exists():
        enc, out = Encoder(c), []
        for s in range(0, len(t), 128):
            h, m = enc(t[s : s + 128])
            out.append(torch.cat(((h * m[..., None]).sum(1) / m.sum(1, keepdim=True), m.sum(1, keepdim=True).float()), 1).cpu().numpy())
        np.save(f, np.concatenate(out).astype(np.float32))
    x = np.load(f)
    words = np.array([max(1, len(s.split())) if c != "csl" else max(1, len(s)) for s in t], float)
    marks = np.array([sum(s.count(k) for k in ",.;?!，。？！；") for s in t], float)
    count = np.stack((np.log(x[:, -1]), np.log(words), x[:, -1] / 20, words / 20, marks), 1)
    return np.concatenate((x[:, :-1], 6 * count), 1).astype(np.float64)


def ridge(x, y, a):
    m, b = x.mean(0), y.mean()
    z = x - m
    k = np.linalg.solve(z.T @ z + a * np.eye(z.shape[1]), z.T @ (y - b))
    return lambda q: (q - m) @ k + b


def report(tag, p, n):
    r = p / n
    print(f"  {tag:10s} total ratio {p.sum() / n.sum():.3f} | mean abs. error {np.abs(p - n).mean():.1f} frames | median |log ratio| {np.median(np.abs(np.log(r))):.3f} | correlation {np.corrcoef(p, n)[0, 1]:.3f}")


def main(c):
    x, v = features(c, "train"), features(c, "val")
    n, m = np.diff(pack(c, "train")["off"]).astype(float), np.diff(pack(c, "val")["off"]).astype(float)
    y, s = np.log(n), x.std(0) + 1e-3
    s[-5:] = 1
    x, v = x / s, v / s
    text = pack(c, "train")["texts"]
    fold = np.unique(text, return_inverse=True)[1] * 7919 % 5  # same sentence, same fold
    best = min((np.mean([np.abs(ridge(x[fold != k], y[fold != k], a)(x[fold == k]) - y[fold == k]).mean() for k in range(5)]), a) for a in (30, 100, 300, 1000, 3000, 10000, 30000))
    f = ridge(x, y, best[1])
    p = np.exp(f(v))
    out = np.zeros(len(y))
    for k in range(5):
        out[fold == k] = np.exp(ridge(x[fold != k], y[fold != k], best[1])(x[fold == k]))
    scale = n.sum() / out.sum()  # exp of a mean log is short on average: total length matched on held-out training sentences
    p = np.clip(p * scale, *np.quantile(n, [0.01, 0.99]))
    print(c, "ridge strength", best[1], "scale %.3f" % scale, flush=True)
    report("this", np.round(p), m)
    report("V23", np.array(frames(c), float), m)
    (ROOT / "plan" / f"{c}_length.json").write_text(json.dumps([int(round(q)) for q in p]))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
