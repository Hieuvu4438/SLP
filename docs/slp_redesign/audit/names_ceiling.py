"""Is the planner weak, or are the names it learns from? (CPU; training names against training glosses, scoring only)

The names found in the training clips are scored exactly as `plan_errors.py` scores the plans of the validation sentences: that is
the most a perfect planner could get. The map name -> gloss is made on one half of the clips and scored on the other half.
usage: names_ceiling.py <corpus> <run>
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
from kit import pack
from recog import align


def main(c, run):
    d, signs = pack(c), json.loads((Path(run) / "signs.json").read_text())
    half = np.random.default_rng(0).permutation(len(d["names"])) % 2
    vote = [collections.defaultdict(collections.Counter) for _ in range(2)]
    for h, name, w in zip(half, d["names"], d["windows"]):
        for g, a, b in signs[name]:
            for x, u, v in w:
                if min(b, v) > max(a, u):
                    vote[h][g][x] += min(b, v) - max(a, u)
    word = [{g: v.most_common(1)[0][0] for g, v in q.items()} for q in vote]
    n = collections.Counter()
    kind = collections.Counter()
    for h, name, r, t in zip(half, d["names"], d["gloss"], d["texts"]):
        p = [word[1 - h].get(g, g) for g, *_ in signs[name]]
        e, hit = align(p, r)[:2]
        n.update(err=e, ref=len(r), plan=len(p), order=len(set(hit)), any=sum((collections.Counter(p) & collections.Counter(r)).values()))
        left = collections.Counter(p) - collections.Counter(r)
        for k in set(range(len(r))) - set(hit):
            kind["in the sentence" if r[k].lower() in t.replace(" ", "" if c == "csl" else " ").lower() else "not in the sentence"] += 1
    print(f"{c}: names of the training clips against their glosses ({n['ref']} signs, {n['plan']} names)")
    print(f"   F1 {200 * n['any'] / (n['ref'] + n['plan']):.1f}  WER {100 * n['err'] / n['ref']:.1f}  in order {100 * n['order'] / n['ref']:.1f} %")
    print("   not found:", {k: f"{100 * v / n['ref']:.1f} %" for k, v in kind.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
