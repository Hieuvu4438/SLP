"""How much of the sign content can a trivial text model recover? (CPU)

One-vs-rest ridge on character n-grams predicts the set of glosses of a sentence. It is given the true
number of glosses, which a generator is not, and it ignores order. It is a lower bound on what the
text tells about the signs, for comparison with the sign recall of V23's motion.
"""

import collections

import numpy as np
from common import split
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

for c in ("phoenix", "csl"):
    tr, va = split(c, "train"), split(c)
    n = collections.Counter(g for x in tr.inputs for g in set(x["gloss"].split()))
    gl = [g for g, k in n.items() if k >= 5]
    ix = {g: i for i, g in enumerate(gl)}
    vec = TfidfVectorizer(analyzer="char" if c == "csl" else "char_wb", ngram_range=(1, 3) if c == "csl" else (3, 6), min_df=2, sublinear_tf=True)
    a = vec.fit_transform([x["text"] for x in tr.inputs])
    y = np.zeros((len(tr.inputs), len(gl)), np.float32)
    for i, x in enumerate(tr.inputs):
        for g in x["gloss"].split():
            if g in ix:
                y[i, ix[g]] = 1
    m = Ridge(alpha=0.5, solver="sparse_cg", fit_intercept=True).fit(a, y)
    p = m.predict(vec.transform([x["text"] for x in va.inputs]))
    hit = collections.defaultdict(list)
    for s, x in zip(p, va.inputs):
        true = set(x["gloss"].split())
        top = {gl[k] for k in np.argsort(-s)[: len(true)]}
        for g in true:
            f = n.get(g, 0)
            hit["all"].append(g in top)
            hit["<=50" if f <= 50 else "51-200" if f <= 200 else ">200"].append(g in top)
    print(c, {k: (round(100 * float(np.mean(v)), 1), len(v)) for k, v in hit.items()}, flush=True)
