"""How much of DTW-JPE is only the length of the clip? The same motion, stretched evenly to several lengths. (CPU, validation, diagnosis)

DTW-JPE adds the cost up along the path, so a shorter clip gets a lower number without signing better. This tells how to read numbers of
papers that do not publish their clip lengths. It is never used to choose a length for our own results.
usage: length_effect.py <corpus> <system> [ratio ...]     system as in parts.outputs of docs/slp_redesign/audit
"""

import sys

import numpy as np
from kit import Scorer, fk_model, split
from parts import outputs


def stretch(x, n):
    at, own = np.linspace(0, len(x) - 1, n), np.arange(len(x))
    return np.stack([np.interp(at, own, x[:, d]) for d in range(x.shape[1])], 1).astype(np.float32)


def main(c, system, *ratios):
    sp = split(c)
    n, S = len(sp.inputs), Scorer(c, fk_model("cpu"))
    x = outputs(c, system, sp)
    for r in [float(q) for q in ratios] or [0.6, 0.7, 0.8, 0.9, 1.0]:
        S(f"{system} x{r:g}", [stretch(np.asarray(x[i], np.float32), max(4, round(r * len(x[i])))) for i in range(n)])
    still = [np.repeat(np.asarray(g, np.float32).mean(0, keepdims=True), len(g), 0) for g in sp.targets]
    S("mean pose of the reference clip, true length (knows the clip)", still)


if __name__ == "__main__":
    main(*sys.argv[1:])
