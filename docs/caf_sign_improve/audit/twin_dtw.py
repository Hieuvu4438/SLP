"""Body/Hand of another signer of the same sentence next to systems, same clips. usage: twin_dtw.py <corpus> <system> ..."""

import sys
import numpy as np
from kit import Scorer, fk_model, split
from parts import outputs

c, *names = sys.argv[1:]
sp = split(c)
z = outputs(c, "other signer", sp)
ids = sorted(set(z).intersection(*(set(outputs(c, n, sp)) for n in names)))
S = Scorer(c, fk_model("cpu"), sub=ids)
real = {i: sp.targets[i] for i in ids}
R = {}
for n in ("other signer", "still", *names):
    o = {i: np.repeat(np.asarray(sp.targets[i]).mean(0, keepdims=True), len(sp.targets[i]), 0) for i in ids} if n == "still" else outputs(c, n, sp)
    S("twin_" + n, [o[i] for i in ids])
    R[n] = (S.last["body"], S.last["hand"], np.array([len(o[i]) / len(sp.targets[i]) for i in ids]))
rng = np.random.default_rng(0)
B = rng.integers(0, len(ids), (2000, len(ids)))
print(c, len(ids), "clips; difference to the other signer, 95 %")
for n, (b, h, l) in R.items():
    b0, h0, _ = R["other signer"]
    q = [np.quantile((x - y)[B].mean(1), (0.025, 0.975)) for x, y in ((b, b0), (h, h0))]
    print(f"{n[:44]:46s} length {l.mean():.2f}  Body {b.mean():.3f} [{q[0][0]:+.3f}, {q[0][1]:+.3f}]  Hand {h.mean():.3f} [{q[1][0]:+.3f}, {q[1][1]:+.3f}]")
