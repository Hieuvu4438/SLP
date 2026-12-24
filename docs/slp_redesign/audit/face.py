"""Jaw and expression: how much they move, and whether they move at the right moments. (CPU)

Amplitude: movement of jaw opening (channel 120) and expression (channels 123:133) per frequency band, as a fraction of the
reference. Agreement: correlation with the reference along the DTW path of the body, against the same with another clip.
usage: face.py <corpus> <system> ...
"""

import sys

import numpy as np
import torch
from jitter import low
from kit import fk_model, joints, split
from parts import outputs
from scipy.signal import butter, sosfiltfilt

from slp.evaluation.metrics import dtw_path

EDGES = [0, 0.5, 1, 2, 3, 5]


def bands(w, fps):
    if len(w) < 40:
        return None
    f = [w.mean(0, keepdims=True)] + [sosfiltfilt(butter(2, q, fs=fps, output="sos"), w, axis=0, padlen=12) for q in EDGES[1:]]
    return [((q - p) ** 2).mean(0) for p, q in zip(f, f[1:])]


def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0) + 1e-9)


def main(c, *names):
    torch.set_num_threads(4)
    fk, va = fk_model("cpu"), split(c)
    fps = {"csl": 30, "phoenix": 25, "how2sign": 24}[c]

    def body(x):
        return joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0].numpy()

    face = lambda x: np.asarray(x, np.float32)[:, 120:133]  # noqa: E731
    chosen = range(0, len(va.inputs), {"phoenix": 1, "csl": 3, "how2sign": 4}[c])
    ref = {i: (body(va.targets[i]), low(face(va.targets[i]), 3)) for i in chosen}
    real = np.mean([b for i in range(len(va.inputs)) if (b := bands(face(va.targets[i]), fps)) is not None], 0)
    for n in names:
        z = outputs(c, n, va)
        B = np.mean([b for i in z if (b := bands(face(z[i]), fps)) is not None], 0)
        jaw, look = np.sqrt(B[:, 0].sum() / real[:, 0].sum()), np.sqrt(np.mean(B[:, 3:].sum(0) / real[:, 3:].sum(0)))
        B = np.sqrt(B / real)
        own, other, ids = [], [], [i for i in ref if i in z]
        for k, i in enumerate(ids if n != "GT" else []):
            b, f = body(z[i]), low(face(z[i]), 3)
            for j, out in ((i, own), (ids[(k + 7) % len(ids)], other)):
                rb, rf = ref[j]
                p = np.asarray(dtw_path(np.linalg.norm(b[:, None] - rb[None], axis=-1).mean(-1)))
                p = p if p.shape[1] == 2 else p.T
                out.append(corr(f[p[:, 0]], rf[p[:, 1]]))
        own, other = (np.array(v) if v else np.full((1, 13), np.nan) for v in (own, other))
        print(f"{n:44s} all bands: jaw {jaw:.2f} expression {look:.2f} | per band: jaw", B[:, 0].round(2).tolist(), "expression", np.sqrt((B[:, 3:] ** 2).mean(1)).round(2).tolist(),
              f"| agreement jaw {own[:, 0].mean():.2f} ({other[:, 0].mean():.2f}) expression {own[:, 3:].mean():.2f} ({other[:, 3:].mean():.2f})", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
