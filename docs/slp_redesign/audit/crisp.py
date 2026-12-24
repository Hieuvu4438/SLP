"""Soft hands: are the fingers of a system as clearly straight or bent as those of people? (CPU)

Extension of a finger = distance base joint - tip / length of the finger (1 = straight). Averaging several hand shapes
leaves every finger half bent. Per system, over all frames in the middle 80 % of the clips with a visible hand:
  extremes   share of fingers below the 20th or above the 80th percentile of real hands (real = 40 %)
  spread     standard deviation of the extension relative to real hands
  distance   1-Wasserstein distance between the distributions, mean over fingers, x 100
  in time    movement of the extension inside a clip (standard deviation) relative to real hands
usage: crisp.py <corpus> <system> ...      systems as in parts.py, or label by system::label
"""

import json
import sys

import numpy as np
import torch
from kit import ROOT, fk_model, joints, split
from parts import outputs

FINGER = ((5, 8), (9, 12), (13, 16), (17, 20))


@torch.no_grad()
def extension(fk, x):
    """[T,133] -> [T,2,4], nan where the hand is missing"""
    x = torch.as_tensor(np.asarray(x, np.float32))
    h = joints(fk, x)[1]
    e = torch.stack([(h[:, :, b] - h[:, :, a]).norm(dim=-1) / sum((h[:, :, k + 1] - h[:, :, k]).norm(dim=-1) for k in range(a, b)) for a, b in FINGER], -1)
    seen = np.linalg.norm(fk.unnormalise(x)[..., 30:120].reshape(len(x), 2, 45), axis=-1) > 1e-4 if hasattr(fk, "unnormalise") else np.ones((len(x), 2), bool)
    e = e.numpy()
    e[~seen] = np.nan
    return e


def middle(x):
    a = len(x) // 10
    return x[a : len(x) - a]


def main(c, *systems):
    from slp.evaluation.smplx_fk import soke_stats

    torch.set_num_threads(6)
    fk, sp = fk_model("cpu"), split(c)
    mean, std = soke_stats()
    fk.unnormalise = lambda x: x.numpy() * std + mean
    real = {i: middle(extension(fk, x)) for i, x in enumerate(sp.targets)}
    q = np.linspace(0, 1, 201)
    pool = np.concatenate(list(real.values()))
    lo, hi, ref = np.nanquantile(pool, 0.2, 0), np.nanquantile(pool, 0.8, 0), np.nanquantile(pool, q, 0)
    inside = np.nanmean([np.nanstd(e, 0) for e in real.values() if np.isfinite(e).all(1).any(0).all()], 0)
    T = {}
    for s in ("GT", *systems):
        s, _, label = s.partition("::")
        z = outputs(c, s, sp)
        E = [middle(extension(fk, z[i])) for i in sorted(z)]
        p = np.concatenate(E)
        ok = np.isfinite(p)
        r = dict(
            extremes=100 * float(((p < lo) | (p > hi))[ok].mean()),
            spread=float((np.nanstd(p, 0) / np.nanstd(pool, 0)).mean()),
            distance=100 * float(np.abs(np.nanquantile(p, q, 0) - ref).mean()),
            in_time=float((np.nanmean([np.nanstd(e, 0) for e in E if np.isfinite(e).all(1).any(0).all()], 0) / inside).mean()),
        )
        T[label or s] = {k: round(v, 3) for k, v in r.items()}
        print(label or s, T[label or s], flush=True)
    f = ROOT / f"crisp_{c}.json"
    f.write_text(json.dumps((json.loads(f.read_text()) if f.exists() else {}) | T, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
