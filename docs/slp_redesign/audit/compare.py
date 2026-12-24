"""Paired comparison of stored validation outputs with 95 % bootstrap intervals over clips. (CPU)

Per clip: SOKE DTW-JPE body and hand, signs read by the gloss reader (hits / signs). The difference to the first system
is resampled clip by clip. --shrink also scales the first system towards its clip mean until its wrist amplitude equals
that of each other system, so that a lower DTW cannot come from smaller movement alone.
usage: compare.py <corpus> <reference system> <system> [...] [--shrink]     systems as in parts.outputs
"""

import sys

import numpy as np
from kit import Scorer, fk_model, split
from parts import outputs


def main(c, *names):
    shrink, names = "--shrink" in names, [a for a in names if a != "--shrink"]
    sp = split(c)
    n, S = len(sp.inputs), Scorer(c, fk_model("cpu"))

    def motion(a):
        z = outputs(c, a, sp)
        return [np.asarray(z[i], np.float32) for i in range(n)]

    def score(tag, x):
        r = S(tag, x)
        return dict(S.last), (r["amp_l"] + r["amp_r"]) / 2

    rng = np.random.default_rng(0)
    B = rng.integers(0, n, (4000, n))
    signs = S.n.astype(float)

    def report(tag, a, b):
        out = []
        for k in ("body", "hand"):
            d = b[k] - a[k]
            q = d[B].mean(1)
            out.append(f"{k} {d.mean():+.3f} [{np.quantile(q, 0.025):+.3f}, {np.quantile(q, 0.975):+.3f}]")
        if "judge" in a:
            d = b["judge"] - a["judge"]
            q = 100 * d[B].sum(1) / signs[B].sum(1)
            out.append(f"signs read {100 * d.sum() / signs.sum():+.1f} [{np.quantile(q, 0.025):+.1f}, {np.quantile(q, 0.975):+.1f}]")
        print(f"{tag}: " + " | ".join(out), flush=True)

    x0 = motion(names[0])
    base, amp0 = score(f"cmp_{names[0]}", x0)
    for a in names[1:]:
        new, amp = score(f"cmp_{a}", motion(a))
        report(f"{a} - {names[0]}", base, new)
        if shrink:
            k = amp / amp0
            y = [q.mean(0) + (q - q.mean(0)) * np.where(np.arange(133) < 120, k, 1.0).astype(np.float32) for q in x0]
            small, got = score(f"cmp_{names[0]}_x{k:.2f}", y)
            report(f"{a} - {names[0]} scaled by {k:.2f} (amplitude {got:.2f}, wanted {amp:.2f})", small, new)


if __name__ == "__main__":
    main(*sys.argv[1:])
