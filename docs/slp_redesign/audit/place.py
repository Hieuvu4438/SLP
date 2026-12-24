"""Signed order of the content words of a new sentence, from text alone; learned from the order found by order.py. (CPU)

Ridge regression: state of the word in the sentence, its spoken place and its neighbours -> place in the signing. The
words are then sorted by predicted place. Checked on held-out training sentences; glosses only check the validation split.
usage: place.py <corpus> <name of order.py>      writes plan/<corpus>_<name>.json and _train.json (held-out predictions)
"""

import json
import sys

import numpy as np
import torch
from content import content
from kit import DEV, ROOT, pack
from order import concordant
from t2m import Encoder


def features(enc, texts, plans):
    out, order = [None] * len(texts), sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for s in range(0, len(order), 128):
        ids = order[s : s + 128]
        h, m, at = enc([texts[i] for i in ids], [(plans[i], None) for i in ids])
        x = (at @ h).cpu().numpy()
        mean = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu().numpy()
        for r, i in enumerate(ids):
            k = len(plans[i])
            p = (np.arange(k) + 0.5) / max(1, k)
            out[i] = np.concatenate((x[r, 1 : k + 1], x[r, 1 : k + 1] - mean[r], np.stack((p, p**2, np.full(k, k / 10), p == p.max(initial=0), p == p.min(initial=1)), 1) * 20), 1)
    return out


def fit(X, y, a):
    m, b = X.mean(0), y.mean()
    Z = X - m
    w = torch.linalg.solve(Z.T @ Z + a * torch.eye(Z.shape[1], dtype=Z.dtype, device=Z.device), Z.T @ (y - b))
    return lambda q: (q - m) @ w + b


def main(c, name):
    enc, d, v = Encoder(c, True), pack(c), pack(c, "val")
    L = json.loads((ROOT / "plan" / f"{c}_{name}_learned.json").read_text())
    gone, S = set(L["dropped"]), L["sentences"]
    texts = sorted(S)
    spoken = [[w for _, w in sorted(zip(S[t][2], S[t][0]))] for t in texts]
    target = [[z for _, z in sorted(zip(S[t][2], S[t][1]))] for t in texts]
    F = features(enc, texts, spoken)
    val = [[w for w in content(c, t) if w not in gone] for t in v["texts"]]
    G = features(enc, v["texts"], val)
    size = np.array([len(s) for s in spoken])
    fold = np.random.default_rng(0).integers(0, 5, len(texts))
    row = np.repeat(np.arange(len(texts)), size)
    X = torch.from_numpy(np.concatenate(F)).double().to(DEV)
    y = torch.tensor([z for t in target for z in t], dtype=torch.float64, device=DEV)
    sort = lambda words, z: [words[k] for k in np.argsort(z, kind="stable")]  # noqa: E731
    signed = [S[t][0] for t in texts]
    print(c, "sentences", len(texts), "| spoken order against the learned one %.1f%% of %d pairs" % concordant(spoken, signed), flush=True)
    best = None
    for a in (100.0, 1000.0, 10000.0, 100000.0):
        p = torch.zeros_like(y)
        for k in range(5):
            te = torch.from_numpy(fold[row] == k).to(DEV)
            p[te] = fit(X[~te], y[~te], a)(X[te])
        parts = np.split(p.cpu().numpy(), np.cumsum(size)[:-1])
        q = concordant([sort(s, z) for s, z in zip(spoken, parts)], signed)[0]
        print(f"  ridge {a:g}: held-out sentences {q:.1f}%", flush=True)
        if best is None or q > best[0]:
            best = q, a, parts
    f = fit(X, y, best[1])
    out = [sort(s, f(torch.from_numpy(g).double().to(DEV)).cpu().numpy()) if s else [] for s, g in zip(val, G)]
    if any(v["gloss"]):
        gloss = [[(content(c, g.lower().replace("-", " ")) or ["?"])[0] if c == "phoenix" else g for g in q] for q in v["gloss"]]
        print("  validation, checked with the gloss: spoken order %.1f%% of %d pairs" % concordant(val, gloss), "| predicted order %.1f%%" % concordant(out, gloss)[0])
    for i in range(0, len(val), len(val) // 6):
        print("   ", " ".join(val[i]), "->", " ".join(out[i]), "| gloss", " ".join(v["gloss"][i]) if v["gloss"] else "")
    known = {t: sort(s, z) for t, s, z in zip(texts, spoken, best[2])}
    (ROOT / "plan" / f"{c}_{name}.json").write_text(json.dumps({str(i): [s, None] for i, s in enumerate(out)}, ensure_ascii=False))
    (ROOT / "plan" / f"{c}_{name}_train.json").write_text(json.dumps({str(i): [known.get(t, []), None] for i, t in enumerate(d["texts"])}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
