"""Does the sentence tell who signs it? P(signer | text) from the frozen sentence states, against the prior.

Logistic regression, folds grouped by video (How2Sign), broadcast (PHOENIX) or sentence (CSL-Daily), so that no fold
sees another clip of the same source. (CPU)
usage: signer_prior.py <corpus> [...]      writes plan/<corpus>_signer.json: one distribution per validation sentence
"""

import json
import re
import sys

import numpy as np
from kit import ROOT, pack
from length import features
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression


def group(c, name, text):
    return name.rsplit("_", 1)[0][:11] if c == "how2sign" else re.sub(r"[-_]\d+$", "", name) if c == "phoenix" else text


def main(c):
    d, v = pack(c), pack(c, "val")
    who = np.array(d["signer"] if "signer" in d else [(re.search(r"-(\d+)-rgb", q) or [0, "?"])[1] for q in d["names"]])
    x, xv = features(c, "train"), features(c, "val")
    g = np.unique([group(c, n, t) for n, t in zip(d["names"], d["texts"])], return_inverse=True)[1]
    ids = sorted(set(who))
    y = np.array([ids.index(w) for w in who])
    p = PCA(128, random_state=0).fit(x[:, :-5])
    f = lambda q: np.concatenate((p.transform(q[:, :-5]) / p.explained_variance_[0] ** 0.5, q[:, -5:] / 6), 1)  # noqa: E731
    z, zv = f(x), f(xv)
    fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
    best = None
    for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        q = np.zeros((len(y), len(ids)))
        for k in range(5):
            m = LogisticRegression(C=a, max_iter=300).fit(z[fold != k], y[fold != k])
            q[np.ix_(fold == k, m.classes_)] = m.predict_proba(z[fold == k])
        loss = -np.log(q[np.arange(len(y)), y].clip(1e-6)).mean()
        if best is None or loss < best[0]:
            best = loss, a, (q.argmax(1) == y).mean()
    prior = np.bincount(y) / len(y)
    print(c, "signers", len(ids), "groups", g.max() + 1, "| held-out log loss prior %.3f" % -np.log(prior[y]).mean(), "text %.3f (C %g, accuracy %.3f, most common %.3f)" % (*best, prior.max()), flush=True)
    m = LogisticRegression(C=best[1], max_iter=300).fit(z, y)
    q = np.zeros((len(zv), len(ids)))
    q[:, m.classes_] = m.predict_proba(zv)
    if c != "phoenix":
        w = [(re.search(r"_P(\d+)_" if c == "csl" else r"-(\d+)-rgb", n) or [0, "?"])[1] for n in v["names"]]
        i = [k for k, a in enumerate(w) if a in ids]
        t = np.array([ids.index(w[k]) for k in i])
        print("   val clips by a training signer", len(i), "of", len(w), "| log loss prior %.3f text %.3f" % (-np.log(prior[t]).mean(), -np.log(q[i, t].clip(1e-6)).mean()), "share in val", {a: round(w.count(a) / len(w), 2) for a in sorted(set(w))}, "in train", dict(zip(ids, prior.round(2))))
    (ROOT / "plan" / f"{c}_signer.json").write_text(json.dumps(dict(signers=ids, p=q.round(4).tolist())))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
