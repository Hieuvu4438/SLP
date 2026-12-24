"""How much of the ground-truth speed is pose-estimation jitter? (CPU)

Low-pass the ground truth at several cut-offs and report speed, amplitude, distance to the original and gloss recall.
usage: jitter.py <corpus>
"""

import sys

import numpy as np
from kit import Scorer
from scipy.signal import butter, sosfiltfilt


def low(x, hz, fps=25):
    if len(x) < 16:
        return x
    return sosfiltfilt(butter(2, hz, fs=fps, output="sos"), x, axis=0, padlen=min(12, len(x) - 1)).astype(np.float32)


def main(c):
    S = Scorer(c, sub=range(0, 519 if c == "phoenix" else 1077, 2 if c == "phoenix" else 4))
    S("ref_gt", S.gt)
    for hz in (6, 4, 3, 2, 1.5, 1):
        S(f"ref_gt_low{hz}", [low(x, hz) for x in S.gt])


if __name__ == "__main__":
    main(sys.argv[1])
