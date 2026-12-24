"""How much a short output helps under the accumulated SOKE DTW: a person who never moves, at several length ratios. (CPU)

usage: length_static.py <corpus> [ratio ...]      ratio = output frames / reference frames, the same for every clip;
"text" = the clip lengths that the pilots predict from the sentence
"""

import sys

import numpy as np
from kit import Scorer, fk_model, frames, split
from parts import outputs


def main(c, *ratios):
    sp = split(c)
    S, pose = Scorer(c, fk_model("cpu")), outputs(c, "mean pose", sp)
    for r in ratios or ("text", 1, 0.9, 0.8, 0.64, 0.5):
        n = frames(c) if r == "text" else [max(2, round(float(r) * len(t))) for t in sp.targets]
        S(f"static_{r}", [np.repeat(pose[i][:1], int(k), 0) for i, k in enumerate(n)])


if __name__ == "__main__":
    main(*sys.argv[1:])
