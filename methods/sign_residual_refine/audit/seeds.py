"""A method against another over several training seeds, seed k with seed k. (CPU, validation)

For every pair: Body, Hand and signs read, as they are and with the clips of the new method stretched evenly to the total length of the
other, since DTW-JPE adds up along the path. Then mean and deviation over the seeds of both, and the mean difference with a 95 % interval
from resampling clips; the seeds are too few to resample, so every one is shown.
usage: seeds.py <corpus> <new,new,...> <old,old,...>     systems as in parts.outputs, e.g. caf:t5_told_s1; kept in outputs/residual/seeds.jsonl
"""

import json
import sys

import numpy as np
from kit import Scorer, fk_model, split
from length_effect import stretch
from parts import outputs


def main(c, new, old):
    new, old = new.split(","), old.split(",")
    assert len(new) == len(old)
    sp = split(c)
    n, S = len(sp.inputs), Scorer(c, fk_model("cpu"))
    B = np.random.default_rng(0).integers(0, n, (4000, n))

    def score(name, factor=1.0):
        z = outputs(c, name, sp)
        x = [np.asarray(z[i], np.float32) for i in range(n)]
        r = S(name if factor == 1 else f"{name} x{factor:.4f}", x if factor == 1 else [stretch(q, max(4, round(factor * len(q)))) for q in x])
        return r, dict(S.last)

    def line(tag, d):
        out = []
        for k in ("body", "hand"):
            q = d[k][B].mean(1)
            out.append(f"{k} {d[k].mean():+.3f} [{np.quantile(q, 0.025):+.3f}, {np.quantile(q, 0.975):+.3f}]")
        for k in ("judge", "reader"):
            if k in d:
                q = 100 * d[k][B].sum(1) / S.n[B].sum(1)
                out.append(f"{k} {100 * d[k].sum() / S.n.sum():+.1f} [{np.quantile(q, 0.025):+.1f}, {np.quantile(q, 0.975):+.1f}]")
        print(f"{tag}: " + " | ".join(out), flush=True)
        return {k: float(v.mean()) for k, v in d.items() if k in ("body", "hand")}

    rows, raw, even = {"new": [], "old": []}, [], []
    for a, b in zip(new, old):
        ra, ca = score(a)
        rb, cb = score(b)
        rows["new"].append(ra), rows["old"].append(rb)
        _, ce = score(a, rb["length"] / ra["length"])
        raw.append({k: ca[k] - cb[k] for k in ca}), even.append({k: ce[k] - cb[k] for k in ce})
        line(f"{a} - {b}, as they are", raw[-1])
        line(f"{a} - {b}, equal length", even[-1])
    for who, r in rows.items():
        print(who, "  ".join(f"{k} {np.mean([q[k] for q in r]):.3f} ± {np.std([q[k] for q in r], ddof=1) if len(r) > 1 else 0:.3f}" for k in ("body", "hand", "judge", "reader", "length", "amp_l", "amp_r") if k in r[0]), flush=True)
    mean = {t: line(f"mean over {len(d)} seeds, {t}", {k: np.mean([q[k] for q in d], 0) for k in d[0]}) for t, d in (("as they are", raw), ("equal length", even))}
    with open("outputs/residual/seeds.jsonl", "a") as f:
        f.write(json.dumps(dict(corpus=c, new=new, old=old, rows=rows, difference=mean)) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
