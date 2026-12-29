"""The official DTW cost by kind of step. (CPU, validation)

both      reference and output move on together
wait ref  the output moves on while the reference stays: frames of the output that nobody asked for
wait out  the reference moves on while the output stays
usage: steps.py <corpus> <system> ...    "person" = another signer with the same sentence
"""
import collections
import sys

import kit
import numpy as np
from joblib import Parallel, delayed
from kin import load
from signer_text import val_signers

from slp.evaluation.metrics import dtw_path


def one(g, r):
    q = np.sqrt(((g[:, None].astype(np.float64) - r[None]) ** 2).sum(-1)).mean(-1)
    a, b = dtw_path(q)
    v = q[a, b]
    da, db = np.diff(a, prepend=-1) > 0, np.diff(b, prepend=-1) > 0
    k = [da & db, da & ~db, ~da & db]
    return [v[m].sum() for m in k] + [m.sum() for m in k] + [len(r), len(g)]


if __name__ == "__main__":
    c, names = sys.argv[1], sys.argv[2:]
    va = kit.split(c)
    o, b, h, ids = load(c, "GT")
    real = {int(i): (b[o[u]:o[u + 1]], h[o[u]:o[u + 1]]) for u, i in enumerate(ids)}
    who = list(val_signers(c, [x["name"] for x in va.inputs]))
    by = collections.defaultdict(list)
    for i, x in enumerate(va.inputs):
        by[x["text"]].append(i)
    two = {i: next((j for j in by[x["text"]] if who[j] != who[i]), None) for i, x in enumerate(va.inputs)}
    for name in names:
        if name == "person":
            P = {i: real[j] for i, j in two.items() if j is not None}
        else:
            p, x, y, own = load(c, name)
            P = {int(i): (x[p[u]:p[u + 1]], y[p[u]:p[u + 1]]) for u, i in enumerate(own)}
        for only in ((False, True) if name != "person" else (True,)):
            I = [i for i in P if not only or two[i] is not None]
            if len(I) < 30:
                continue
            for lab, f in (("Body", lambda z: z[0]), ("Hand R", lambda z: z[1][:, 1]), ("Hand L", lambda z: z[1][:, 0])):
                R = np.array(Parallel(12)(delayed(one)(f(P[i]), f(real[i])) for i in I), float)
                m = R.mean(0)
                print(f"{c} {name:20s} {'two-person clips' if only else 'all clips':16s} {lab:6s} {m[:3].sum():.2f} = both {m[0]:.2f} + output alone {m[1]:.2f} + reference alone {m[2]:.2f} | steps {m[3:6].sum() / m[6]:.3f} per real frame ({m[3] / m[6]:.2f} + {m[4] / m[6]:.2f} + {m[5] / m[6]:.2f}) | cm per step {100 * m[0] / m[3]:.2f} {100 * m[1] / m[4]:.2f} {100 * m[2] / m[5]:.2f} | output length {m[7] / m[6]:.3f}", flush=True)
