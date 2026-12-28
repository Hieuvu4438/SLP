"""our own readers and distances on signals of known content. usage: known_scores.py <corpus> <system> ..."""

import sys
import numpy as np
from kit import Scorer, fk_model, split
from parts import outputs

c, *names = sys.argv[1:]
sp = split(c)
n = len(sp.inputs)
S = Scorer(c, fk_model("cpu"))
rng = np.random.default_rng(0)
B = rng.integers(0, n, (2000, n))
twin = np.isin(np.arange(n), list(outputs(c, "other signer", sp)))
rows = []
for a in names:
    z = outputs(c, a, sp)
    r = S("ctl_" + a, [z[i] for i in range(n)])
    k = S.last
    m = twin if a.endswith("known_other") else np.ones(n, bool)
    q = {t: 100 * k[t][m].sum() / S.n[m].sum() for t in ("judge", "reader") if t in k}
    b = np.flatnonzero(m)[rng.integers(0, m.sum(), (2000, m.sum()))]
    ci = {t: np.quantile(100 * k[t][b].sum(1) / S.n[b].sum(1), (0.025, 0.975)) for t in q}
    rows.append(
        f"{a[:46]:48s} n {m.sum():5d}  Body {k['body'][m].mean():.3f}  Hand {k['hand'][m].mean():.3f}  "
        + "  ".join(f"{t} {v:5.1f} [{ci[t][0]:.1f}, {ci[t][1]:.1f}]" for t, v in q.items())
        + f"  amp {r['amp_l']:.2f}/{r['amp_r']:.2f}"
    )
print("\n".join(rows))
