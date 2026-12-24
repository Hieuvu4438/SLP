"""Does the slow part of real signing tell which signs it holds, or the fast part? (CPU, real clips only)

The movement of trunk, arms and face of a real clip is cut at <f> Hz. One side is replaced by that of a clip with another
sentence of the same signer; two readers of signs then say what is left. The fingers stay (first block) or are treated the
same way (second block).
usage: slow_content.py <corpus> <f> [<f> ...]
"""

import sys

import numpy as np
from jitter import low
from kit import Scorer, split
from signer_text import val_signers

U, ALL = [*range(30), *range(120, 133)], list(range(133))


def partner(names, who, texts, size, rng):
    """another clip of the same signer with another sentence, the closest in length of ten random ones"""
    out = []
    for i in range(len(names)):
        some = [j for j in range(len(names)) if who[j] == who[i] and texts[j] != texts[i]] or [j for j in range(len(names)) if texts[j] != texts[i]]
        some = rng.permutation(some)[:10]
        out.append(int(min(some, key=lambda j: abs(size[j] - size[i]))))
    return out


def stretched(x, n):
    t = np.linspace(0, len(x) - 1, n)
    k = np.minimum(t.astype(int), len(x) - 2)
    return x[k] + (t - k)[:, None] * (x[k + 1] - x[k])


def looped(x, n):
    """x as it is, to and fro until it is long enough"""
    y = np.concatenate([x, x[-2:0:-1]])
    return np.concatenate([y] * (n // len(y) + 1))[:n]


def main(c, *borders):
    va = split(c)
    ids = list(range(0, len(va.targets), 1 if c == "phoenix" else 3))
    S = Scorer(c, sub=ids)
    names, texts = [va.inputs[i]["name"] for i in ids], [va.inputs[i]["text"] for i in ids]
    who, gt = val_signers(c, names), [np.asarray(va.targets[i], np.float32) for i in ids]
    mate = partner(names, who, texts, [len(x) for x in gt], np.random.default_rng(0))
    print(c, len(ids), "clips; share with a partner of the same signer:", round(float(np.mean([who[i] == who[j] for i, j in enumerate(mate)])), 2), flush=True)
    S("real", gt)
    S("another clip, fingers of its own", [np.concatenate([stretched(gt[j], len(x))[:, :30], x[:, 30:120], stretched(gt[j], len(x))[:, 120:]], 1) for x, j in zip(gt, mate)])
    for u, what in ((U, "arms and face"), (ALL, "whole body")):
        for f in map(float, borders):
            rows = {k: [] for k in ("slow part alone", "fast part alone", "slow part of another clip", "fast part of another clip")}
            for x, j in zip(gt, mate):
                s, z = low(x, f), gt[j]
                other = low(z, f)
                for k, v in zip(rows, (s, x - s + x.mean(0), x - s + stretched(other, len(x)), s + looped(z - other, len(x)))):
                    y = x.copy()
                    y[:, u] = v[:, u]
                    rows[k].append(y)
            for k, y in rows.items():
                S(f"{what}, border {f:g} Hz: {k}", y)


if __name__ == "__main__":
    main(*sys.argv[1:])
