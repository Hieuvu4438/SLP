"""Does the network guess the resting posture too boldly? (CPU, validation, diagnosis)

The mean over the clip of trunk, neck and collars moves by a share towards (a) the mean of the training clips or (b) what a ridge
regression says from the words of the sentence; the movement around it stays. Target and share are chosen on one half of the clips.
usage: posture_shrink.py <corpus> <output> [clips=600]
"""

import sys

import kit
import numpy as np
import torch
from parts import PART, outputs
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV

c, name = sys.argv[1:3]
many = int(sys.argv[3]) if len(sys.argv) > 3 else 600
torch.set_num_threads(8)
va, tr, fk = kit.split(c), kit.split(c, "train"), kit.fk_model("cpu")
dims = [3 * q + k for p in ("neck_head", "collar") for q in PART[p] for k in range(3)]
M = np.stack([np.asarray(t, np.float32)[:, dims].mean(0) for t in tr.targets])
P = outputs(c, name, va)
ids = np.random.default_rng(1).permutation(sorted(P))[:many]
G = np.stack([np.asarray(va.targets[i], np.float32)[:, dims].mean(0) for i in ids])
own = np.stack([np.asarray(P[i], np.float32)[:, dims].mean(0) for i in ids])
v = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=3) if c == "csl" else TfidfVectorizer(ngram_range=(1, 2), min_df=3)
X = v.fit_transform([x["text"] for x in tr.inputs])
some = np.random.default_rng(0).permutation(X.shape[0])[:12000]
r = RidgeCV(alphas=(1, 3, 10, 30, 100, 300)).fit(X[some], M[some])
said = r.predict(v.transform([va.inputs[i]["text"] for i in ids])).astype(np.float32)
goal = dict(mean=np.repeat(M.mean(0)[None], len(ids), 0), ridge=said)
far = lambda z: round(float(np.linalg.norm(z - G, axis=1).mean()), 3)  # noqa: E731
print(f"{c} {name}: distance to the posture of the reference: own {far(own)}, train mean {far(goal['mean'])}, ridge {far(said)} (alpha {r.alpha_}), half own half ridge {far((own + said) / 2)}", flush=True)
gt, half = [np.asarray(va.targets[i], np.float32) for i in ids], np.arange(len(ids)) % 2 == 0
S = {}
for g, to in goal.items():
    for share in (0, 0.25, 0.5, 0.75, 1):
        if share == 0 and S:
            continue
        x = []
        for k, i in enumerate(ids):
            q = np.asarray(P[i], np.float32).copy()
            q[:, dims] += share * (to[k] - own[k])
            x.append(q)
        S[g, share] = kit.dtw(fk, x, gt)
        b, h = S[g, share]
        print(f"  {g:6s} {share:4}: Body {b.mean():.3f}  Hand {h.mean():.3f}", flush=True)
base = S["mean", 0]
best = min(S, key=lambda k: S[k][0][half].mean())
d, e = (S[best][k][~half] - base[k][~half] for k in (0, 1))
ci = lambda z: 1.96 * z.std() / len(z) ** 0.5  # noqa: E731
print(f"chosen on one half: {best}; on the other half Body {d.mean():+.3f} ± {ci(d):.3f}, Hand {e.mean():+.3f} ± {ci(e):.3f}")
