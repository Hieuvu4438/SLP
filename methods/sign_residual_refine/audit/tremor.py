"""Does a system tremble, and how much of its scores is that? (validation, CPU; needs the scorer of docs/slp_redesign/audit)

The poses are fitted to video and tremble themselves, and so do the readers' training clips: a system can gain content by trembling.
Per system, for the wrists relative to the pelvis and the fingertips relative to the wrist: the share of the acceleration energy above 4 Hz and
its size relative to the reference. A token lasts 4 frames, so this is made inside the tokens. Then all scores as they are and after smoothing
over time (Hann window of 9 frames), which is a diagnosis and never part of a method.
usage: tremor.py <corpus> <label=run folder> ..."""

import sys
from pathlib import Path

import kit
import numpy as np
import torch

FPS = {"phoenix": 25, "csl": 30, "how2sign": 24}
TIPS = [4, 8, 12, 16, 20]


def fast(motions: list, fk, fps: int) -> np.ndarray:
    """share and size above 4 Hz of the wrists, then of the fingertips"""
    rows = []
    for x in motions:
        with torch.no_grad():
            body, hands = kit.joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
        row = []
        for w in ((body[:, 5:7] - body[:, :1]).numpy(), hands[:, :, TIPS].flatten(1, 2).numpy()):
            a = np.diff(w, 2, axis=0) * fps**2
            power = (np.abs(np.fft.rfft(a, axis=0)) ** 2).sum((1, 2))
            high = power[np.fft.rfftfreq(len(a), 1 / fps) > 4].sum()
            row += [high / power.sum(), np.sqrt(high / w.shape[1]) / len(a)]
        rows.append(row)
    return np.mean(rows, 0)


def smooth(x: np.ndarray) -> np.ndarray:
    w = np.hanning(11)[1:-1]
    p = np.pad(x, ((4, 4), (0, 0)), mode="edge")
    return np.stack([np.convolve(q, w / w.sum(), "valid") for q in p.T], 1).astype(np.float32)


def main(c: str, *runs: str) -> None:
    torch.set_num_threads(8)
    va, fk = kit.split(c), kit.fk_model("cpu")
    some = np.sort(np.random.default_rng(0).choice(len(va.inputs), min(400, len(va.inputs)), False))
    score = kit.Scorer(c, fk)
    real = fast([va.targets[i] for i in some], fk, FPS[c])
    print(f"reference: share above 4 Hz: wrists {real[0]:.3f}, fingertips {real[2]:.3f}", flush=True)
    for name, folder in (r.split("=") for r in runs):
        z = np.load(Path(folder) / "predictions.npz")
        x = [z[i["name"].replace("/", "__")] for i in va.inputs]
        m = fast([x[i] for i in some], fk, FPS[c])
        print(f"{name}: wrists {m[0]:.3f}, size x{m[1] / real[1]:.2f} | fingertips {m[2]:.3f}, size x{m[3] / real[3]:.2f}", flush=True)
        score(name, x)
        score(f"{name}, smoothed", [smooth(q) for q in x])


if __name__ == "__main__":
    main(*sys.argv[1:])
