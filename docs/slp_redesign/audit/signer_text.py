"""How much of the DTW error is the signer's constant pose, and can the text tell who signs? (CPU, validation split)

A linear classifier text -> signer is fitted on the training clips. Every system is then shifted by a constant per clip in
joint space: towards the signer guessed from the text, towards the true signer, or onto the clip's own mean (oracle).
usage: signer_text.py <corpus>
"""

import collections
import json
import re
import sys

import numpy as np
import torch
from kit import ROOT, fk_model, frames, joints, pack


def signers(d, c):
    return [re.search(r"-(\d+)-rgb", n).group(1) for n in d["names"]] if c == "how2sign" else None


def val_signers(c, names):
    """Signer of every validation clip; read only for this analysis, never given to a model."""
    if c == "how2sign":
        return [re.search(r"-(\d+)-rgb", n).group(1) for n in names]
    if c == "csl":
        return [re.search(r"P(\d+)", n).group(1) for n in names]
    import gzip
    import pickle

    f = "data/raw/soke/Phoenix_2014T/phoenix14t.dev"
    try:
        L = pickle.load(gzip.open(f))
    except OSError:
        L = pickle.load(open(f, "rb"))
    m = {q["name"].split("/")[-1]: q["signer"] for q in L}
    return [m[n.split("/")[-1]] for n in names]


def main(c):
    from common import load
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from slp.evaluation.metrics import dtw_cost

    tr, va = pack(c, "train"), pack(c, "val")
    s = tr.get("signer") or signers(tr, c)
    v = val_signers(c, va["names"])
    print("train signers", collections.Counter(s).most_common(10), "| val", collections.Counter(v).most_common(10))
    f = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3) if c == "csl" else TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    X = f.fit_transform(tr["texts"])
    m = LogisticRegression(max_iter=300, C=3.0).fit(X, s)
    P = m.predict_proba(f.transform(va["texts"]))
    K = list(m.classes_)
    prior = np.array([s.count(k) for k in K]) / len(s)
    ix = np.array([K.index(q) if q in K else -1 for q in v])
    ok = ix >= 0
    print(f"text -> signer: top-1 {100 * np.mean(P.argmax(1)[ok] == ix[ok]):.1f}%, always the commonest {100 * np.mean(ix[ok] == prior.argmax()):.1f}%, log loss {-np.log(P[ok, ix[ok]].clip(1e-9)).mean():.3f} against prior {-np.log(prior[ix[ok]]).mean():.3f}, unseen val signers {np.mean(~ok):.3f}")
    fk = fk_model()

    def js(x):
        b, h = joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
        return b.numpy(), h.numpy()

    # mean joints per signer from a sample of training frames
    rng, mb, mh = np.random.default_rng(0), {}, {}
    sig = np.repeat(np.arange(len(s)), np.diff(tr["off"]))
    lab = np.array([K.index(q) for q in s])[sig]
    for k in range(len(K)):
        i = np.flatnonzero(lab == k)
        i = np.sort(rng.choice(i, min(6000, len(i)), replace=False))
        b, h = js(tr["X"][i])
        mb[k], mh[k] = b.mean(0), h.mean(0)
    MB, MH = np.stack([mb[k] for k in range(len(K))]), np.stack([mh[k] for k in range(len(K))])
    gb, gh = np.tensordot(prior, MB, 1), np.tensordot(prior, MH, 1)
    n = frames(c)
    ids = range(len(va["texts"])) if len(va["texts"]) < 1100 else sorted(rng.choice(len(va["texts"]), 700, replace=False))
    z = load(f"{c}_free")
    R = collections.defaultdict(list)
    for i in ids:
        g = va["X"][va["off"][i] : va["off"][i + 1]]
        G = js(g)
        W = js(z[i])
        p, t = P[i], ix[i]
        off = {"none": (0, 0), "text": (np.tensordot(p, MB, 1) - gb, np.tensordot(p, MH, 1) - gh)}
        if t >= 0:
            off["true"] = (MB[t] - gb, MH[t] - gh)
        still = (np.repeat(gb[None], n[i], 0), np.repeat(gh[None], n[i], 0))
        for name, base in (("still", still), ("v23", W)):
            q = dict(off)
            q["clip"] = (G[0].mean(0) - base[0].mean(0), G[1].mean(0) - base[1].mean(0))
            for o, (a, b) in q.items():
                x, y = base[0] + a, base[1] + b
                cb = np.linalg.norm(x[:, None] - G[0][None], axis=-1).mean(-1)
                ch = [np.linalg.norm(y[:, None, k] - G[1][None, :, k], axis=-1).mean(-1) for k in (0, 1)]
                R[name, o].append([dtw_cost(cb)[0], np.mean([dtw_cost(u)[0] for u in ch])])
    out = {}
    for k, r in R.items():
        out["/".join(k)] = np.mean(r, 0).round(3).tolist()
        print("%-6s shift %-5s body %.3f hand %.3f (%d clips)" % (*k, *np.mean(r, 0), len(r)))
    (ROOT / f"signer_text_{c}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
