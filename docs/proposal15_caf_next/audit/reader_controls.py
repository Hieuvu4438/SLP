"""Does the CSL reader fail on V23 because the motion is smooth, or because the signs are wrong? (CPU)

Every control starts from ground truth of the 280 validation sentences signed by two people:
smoothing, shrinking, retiming on the other signer, and the frame-wise mean of the two valid
renditions after DTW alignment. The mean is taken on joint rotations and projected back to SO(3).
"""

import collections

import numpy as np
import torch
from common import OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX as FKCls
from probes import _fast_dtw_path, cost, state
from recog import Reader, batched, decode, rates
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

from slp.data.sign_smplx import load_stats

FK = None
MEAN, STD = load_stats("third_party/SOKE/deps/stats")


def smooth(x, w):
    return uniform_filter1d(x, w, axis=0, mode="nearest").astype(np.float32)


def blend(x, y, w=0.5):
    """Mean of two aligned pose sequences, rotation-wise for the 120 axis-angle channels."""
    a, b = x * STD + MEAN, y * STD + MEAN
    out = (1 - w) * a + w * b
    p, q = (Rotation.from_rotvec(k[:, :120].reshape(-1, 3)) for k in (a, b))
    d = (p.inv() * q).as_rotvec()
    out[:, :120] = (p * Rotation.from_rotvec(w * d)).as_rotvec().reshape(len(x), 120)
    return ((out - MEAN) / STD).astype(np.float32)


def one(a, b):
    global FK
    torch.set_num_threads(1)
    FK = FK or FKCls().eval()
    with torch.no_grad():
        i, j = _fast_dtw_path(cost(state(FK, b)[0], state(FK, a)[0]))
    pick = np.array([i[j == t][(j == t).sum() // 2] for t in range(len(a))])
    warped = b[pick]
    return warped, blend(a, warped)


def main():
    torch.set_num_threads(8)
    va = split("csl")
    d = torch.load(OUT / "csl_reader.pt", weights_only=False)
    net = Reader(81, len(d["vocab"]))
    net.load_state_dict(d["state"])
    ix = {g: k for k, g in enumerate(d["vocab"])}
    by = collections.defaultdict(list)
    for i, x in enumerate(va.inputs):
        by[x["text"]].append(i)
    pairs = [(v[0], k) for v in by.values() for k in v[1:] if va.inputs[k]["name"].split("_")[1] != va.inputs[v[0]]["name"].split("_")[1]]
    pairs += [(b, a) for a, b in pairs]
    pairs = pairs[::2]
    print("directed pairs", len(pairs), flush=True)
    gt = [np.asarray(va.targets[a], np.float32) for a, _ in pairs]
    w = Parallel(n_jobs=8)(delayed(one)(va.targets[a], va.targets[b]) for a, b in pairs)
    free = load("csl_free")
    arms = {
        "gt": gt, "smooth 5": [smooth(x, 5) for x in gt], "smooth 9": [smooth(x, 9) for x in gt],
        "shrink 0.7": [x.mean(0) + 0.7 * (x - x.mean(0)) for x in gt], "shrink 0.5": [x.mean(0) + 0.5 * (x - x.mean(0)) for x in gt],
        "other signer, own timing": [np.asarray(va.targets[b], np.float32) for _, b in pairs],
        "other signer, retimed": [x for x, _ in w], "mean of two signers": [y for _, y in w],
        "v23": [free[a] for a, _ in pairs],
    }
    ref = [[ix.get(g, -1) for g in va.inputs[a]["gloss"].split()] for a, _ in pairs]
    fk = FKCls().eval()
    speed = lambda s: np.mean([np.abs(np.diff(x[:, :30], axis=0)).mean() for x in s])
    base = speed(gt)
    for k, s in arms.items():
        r = rates(decode(net, batched(fk, s)), ref)
        print(f"{k:26s} recall {r['recall']:.1f}  WER {r['wer']:.1f}  length {r['len_ratio']:.2f}  pose speed/GT {speed(s) / base:.2f}", flush=True)


if __name__ == "__main__":
    main()
