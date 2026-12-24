"""Does V23 use the same repertoire of handshapes, places and orientations as signers? (CPU)

Codebooks come from training clips only. References: validation truth against a second disjoint
half (noise floor), codec round trip, V23, Stage-2 parent and a one-step V23 estimate.
Frames with a zero-filled hand are excluded for handshape and orientation of that hand.
"""

import sys

import numpy as np
import pandas as pd
import torch
from common import NAMES, OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, state
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

FK = None
FLIP = np.array([-1.0, 1.0, 1.0])


def feats(seqs):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    out = []
    with torch.no_grad():
        for x in seqs:
            b, h, c, r, valid, _ = state(FK, x)
            w = b[:, 5:7] - b[:, :1]
            shape = c[:, :, [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]].reshape(len(x), 2, -1)
            out.append(dict(place=w.astype(np.float32), shape=shape.astype(np.float32), rot=r[..., :2].reshape(len(x), 2, 6).astype(np.float32), valid=valid))
    return out


def run(seqs):
    parts = np.array_split(np.arange(len(seqs)), min(40, len(seqs)))
    return [f for r in Parallel(n_jobs=8)(delayed(feats)([seqs[k] for k in p]) for p in parts) for f in r]


def pool(fs, key, side):
    return np.concatenate([f[key][:, side][f["valid"][:, side] if key != "place" else slice(None)] for f in fs])


def main(c):
    va, tr = split(c), split(c, "train")
    rng = np.random.default_rng(3)
    ids = rng.choice(len(tr.inputs), 900, replace=False)
    bank = run([tr.targets[i] for i in ids])
    sub = np.linspace(0, len(va.inputs) - 1, 150, dtype=int)
    free = load(f"{c}_free")
    arms = {"gt_all": run([va.targets[i] for i in range(len(va.inputs))])}
    arms["v23_all"] = run([free[i] for i in range(len(va.inputs))])
    gt_valid = arms["gt_all"]
    for f, g in zip(arms["v23_all"], gt_valid):  # same share of observed frames per side
        f["valid"] = np.ones_like(f["valid"])
    arms["gt_sub"] = [gt_valid[i] for i in sub]
    for tag, name in (("codec", f"{c}_codec"), ("v23_sub", f"{c}_draw0"), ("one_step", f"{c}_ode1"), ("stage2", f"{c}_s2draw0")):
        try:
            p = load(name)
        except FileNotFoundError:
            continue
        arms[tag] = run([p[i] for i in sub])
        if tag != "codec":
            for f in arms[tag]:
                f["valid"] = np.ones_like(f["valid"])
    rows = []
    for key, k in (("shape", 100), ("place", 64), ("rot", 64)):
        for side, name in ((1, "right"), (0, "left")):
            km = MiniBatchKMeans(k, random_state=0, n_init=5, batch_size=4096).fit(pool(bank, key, side)[::3])
            cen = km.cluster_centers_

            def hist(x):
                return np.bincount(km.predict(x.astype(cen.dtype)), minlength=k) / len(x)

            train_h = hist(pool(bank, key, side))
            for tag, fs in arms.items():
                x = pool(fs, key, side)
                ref = pool(arms["gt_all" if tag.endswith("_all") else "gt_sub"], key, side)
                p, q = hist(x), hist(ref)
                m = (p + q) / 2
                js = 0.5 * sum(np.sum(u[u > 0] * np.log2(u[u > 0] / m[u > 0])) for u in (p, q))
                per_clip = np.mean([len(np.unique(km.predict(pool([f], key, side).astype(cen.dtype)))) for f in fs if (f["valid"][:, side].any() or key == "place")])
                order = np.argsort(q)
                tail = np.zeros(k, bool)
                tail[order[np.cumsum(q[order]) <= 0.5]] = True
                rows.append(
                    dict(
                        corpus=c, feature=key, side=name, arm=tag,
                        perplexity=2 ** -np.sum(p[p > 0] * np.log2(p[p > 0])),
                        js=js, tail_mass=p[tail].sum() / q[tail].sum(),
                        lost=np.sum(q[(p < 0.25 * q)]),
                        per_clip=per_clip,
                        to_centroid=cdist(x[::7], cen).min(1).mean(),
                        spread=np.sqrt(((x - x.mean(0)) ** 2).sum(-1).mean()),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{c}_inventory.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    for c in sys.argv[1:] or NAMES:
        main(c)
