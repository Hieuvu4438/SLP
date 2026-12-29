"""Does the published metric reward throwing depth away? (CPU, CSL-Daily train pairs)

A second person signs the same sentence: a perfect "generator". One axis of that motion is replaced by its mean over the training sample, then the SOKE Body
DTW-JPE against the first person is computed again. Removing real information must raise the error; if it lowers the error, the axis is noise to the metric.
usage: flatten_axis.py <n pairs>"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from second_signer import dtw, pairs, views  # noqa: E402

from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

if __name__ == "__main__":
    import torch

    torch.set_num_threads(8)
    P = pairs(int(sys.argv[1]))
    fk = SMPLXJoints("cpu", load_stats=False)
    A, B = (views(fk, [p[k] for p in P], 2) for k in (0, 1))
    m = [np.concatenate([v[p] for v in B]).mean(0) for p in range(3)]
    one = lambda x: np.ones(x.shape[:2], np.float32)  # noqa: E731
    d = lambda x, y: 2 * dtw(x.reshape(len(x), -1).astype(np.float32), y.reshape(len(y), -1).astype(np.float32), one(x), one(y), 3, False)  # noqa: E731
    R = {}
    for i, (a, b) in enumerate(zip(A, B)):
        w = B[(i + 1) % len(B)]
        for name, ax in (("as signed", None), ("across flattened", 0), ("up flattened", 1), ("DEPTH flattened", 2)):
            for who, s in (("second signer", b), ("another sentence", w)):
                x = [s[p].copy() for p in range(3)]
                if ax is not None:
                    for p in range(3):
                        x[p][..., ax] = m[p][:, ax]
                R.setdefault((who, name), []).append([d(a[0], x[0]), (d(a[1], x[1]) + d(a[2], x[2])) / 2])
        x = [np.broadcast_to(m[p], b[p].shape) for p in range(3)]
        R.setdefault(("frozen mean pose", ""), []).append([d(a[0], x[0]), (d(a[1], x[1]) + d(a[2], x[2])) / 2])
    for k, v in R.items():
        v = np.array(v)
        print(f"{k[0]:17s} {k[1]:17s} Body {v[:, 0].mean():6.2f}  Hand {v[:, 1].mean():6.2f}")
    base, flat = (np.array(R["second signer", n]) for n in ("as signed", "DEPTH flattened"))
    print("share of pairs whose Body score improves when depth is thrown away:", round(100 * (flat[:, 0] < base[:, 0]).mean(), 1), "%; Hand", round(100 * (flat[:, 1] < base[:, 1]).mean(), 1), "%")
