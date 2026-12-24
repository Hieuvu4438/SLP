"""Is 'more error on critical articulators' more than plain shrinkage to the mean? (CPU)

Same numbers as critical.py plus two artificial predictors: the global mean segment, and the true
validation segment shrunk to the global mean by V23's own lexical gain per articulator.
"""

import collections

import numpy as np
import pandas as pd
from common import OUT
from critical import ART, build, stats


def main():
    seg = build()
    n = collections.Counter(g for g, *_ in seg["train"])
    keep = {g for g, k in n.items() if k >= 12}
    d = stats(seg["train"], keep)
    mu = np.concatenate(list(d.values())).mean(0)
    crit = pd.read_csv(OUT / "phoenix_criticality.csv", index_col=0)
    gain = dict(place_L=0.97, place_R=0.64, rot_L=0.87, rot_R=0.62, shape_L=0.63, shape_R=0.57)
    rows = []
    for a, s in ART.items():
        q = pd.qcut(crit[a], 3, labels=["free", "mid", "critical"])
        for lv in ("free", "mid", "critical"):
            t = [(g, x) for g, _, _, x in seg["val"] if g in q.index and q[g] == lv]
            w = lambda g: d[g][..., s].var(0, ddof=1).sum(-1).mean()
            e = lambda g, x: ((x - d[g].mean(0))[:, s] ** 2).sum(-1).mean() / w(g)
            p = [(g, x) for g, _, _, x in seg["v23"] if g in q.index and q[g] == lv]
            rows.append(dict(articulator=a, level=lv, val=np.mean([e(g, x) for g, x in t]), v23=np.mean([e(g, x) for g, x in p]),
                             mean_pose=np.mean([e(g, mu) for g, _ in t]), shrunk_gt=np.mean([e(g, mu + gain[a] * (x - mu)) for g, x in t])))
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    main()
