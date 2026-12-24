"""Post hoc How2Sign correction. Other validation clips; no new independent split."""

import numpy as np
import json
from prepare import load, HERE, ROOT, split
from diagnose import groups, decompose, ci, score, norm, speed
from transport import correct, normalize, gram, fk_all, DifferentiableSMPLXFK
from binding import features, cover

ds = "how2sign"
sp = split(ds)
ids = np.setdiff1d(
    np.arange(len(sp.inputs)),
    np.random.default_rng(1313).choice(len(sp.inputs), 192, replace=False),
)
labels = np.array(groups(ds, sp))[ids]
p, raw, gt = [load(ds, k) for k in ["pred", "pose", "gt"]]
prior = np.load(ROOT / f"{ds}_ridge.npz")["prior"]
fk = DifferentiableSMPLXFK().cuda().eval()
out = [correct(raw[i], p[i], prior, band=True)[1] for i in ids]
X = fk_all(fk, out)
results = []
for i, b, y in zip(ids, X, out, strict=True):

    def evaluate(a, f):
        d = score(decompose(a, f), g)
        w = a[:, 5:7] - a[:, :1]
        d.update(
            jerk=100 * norm(np.diff(w, n=3, axis=0)).mean(),
            faster=float(speed(w)[0] > speed(w)[1]),
            energy_err=np.square(normalize(gram(w)) - normalize(gram(g[2]))).sum(),
            coverage=cover(features(a), features(gt[i]))[5],
        )
        return d

    g = decompose(gt[i], sp.targets[int(i)])
    r = evaluate(p[i], raw[i])
    s = evaluate(b, y)
    results.append([list(r.values()), list(s.values())])
a, z = np.array(results).transpose(1, 0, 2)
report = dict(
    n=len(ids),
    groups=len(set(labels)),
    raw=dict(zip(r, a.mean(0).tolist())),
    corrected=dict(zip(r, z.mean(0).tolist())),
    diff=dict(zip(r, ci(z - a, labels))),
)
(HERE / "smooth.json").write_text(json.dumps(report, indent=2))
