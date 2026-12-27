"""Distance to real motion by three pairs of eyes: the two sign readers, and plain geometry without any network. (CPU)

geometry: windows of 1 s (step 0.2 s) of the 6 Hz low-passed positions of the 12 body joints from the pelvis and of the finger tips
from their wrist, as 8 cosine coefficients per coordinate, reduced to the 64 main directions of the reference
usage: real_two.py <corpus> <system>[::label] ..."""
import sys

import numpy as np
import torch
from jitter import low
from kit import fk_model, joints, split
from lively import feats, frechet
from parts import outputs
from recog import batched
from retrieve import readers
from scipy.fft import dct

torch.set_num_threads(4)
c = sys.argv[1]
va, fk, nets = split(c), fk_model("cpu"), readers(c)


@torch.no_grad()
def windows(x):
    b, h = joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
    v = np.concatenate((b.numpy().reshape(len(x), -1), h.numpy()[:, :, [4, 8, 12, 16, 20]].reshape(len(x), -1)), 1)
    if len(v) < 25:
        return np.zeros((0, 8 * v.shape[1]))
    v = low(v, 6)
    return np.stack([dct(v[t : t + 25], axis=0, norm="ortho")[:8].ravel() for t in range(0, len(v) - 24, 5)])


gt = [np.asarray(t, np.float32) for t in va.targets]
R = {k: feats(net[0], batched(fk, gt)) for k, net in nets.items()}
W = np.concatenate([windows(x) for x in gt])
mean, V = W.mean(0), np.linalg.svd(W - W.mean(0), full_matrices=False)[2][:64]
half = np.random.default_rng(0).permutation(len(gt))
A, B = (np.concatenate([windows(gt[i]) for i in q]) for q in np.array_split(half, 2))
print(f"columns: {' '.join(R)} geometry(cm2)     reference against itself, two halves: geometry {1e4 / 25 * frechet((A - mean) @ V.T, (B - mean) @ V.T):.1f}", flush=True)
for a in sys.argv[2:]:
    name, label = a.split("::")[0], a.split("::")[-1]
    z = outputs(c, name, va)
    y = [np.asarray(z[i], np.float32) for i in sorted(z)]
    f = [frechet(feats(nets[k][0], batched(fk, y)), R[k]) for k in R]
    g = 1e4 / 25 * frechet((np.concatenate([windows(x) for x in y]) - mean) @ V.T, (W - mean) @ V.T)
    print(f"{label:34s} " + " ".join(f"{q:7.1f}" for q in f) + f" {g:9.1f}", flush=True)
