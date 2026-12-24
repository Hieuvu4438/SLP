"""Is there a shorter way? The distance that a transport carries the validation renderings, against the shortest way between the same two
distributions as far as their second moments tell (Gelbrich bound on the Wasserstein-2 distance, per frequency, all channels of trunk, arms, face
together). Windows of 64 frames, movement around the window mean. (CPU)  usage: way_bound.py <corpus> <start> <system> ..."""

import sys
import numpy as np
import torch
from kit import ROOT, split
from parts import outputs

c, start, *names = sys.argv[1:]
va = split(c)
L = 64
U = [*range(30), *range(120, 133)]
sig = torch.load(ROOT / "ckpt" / f"{c}_transport[parts=arms,pairs=held].pt", map_location="cpu", weights_only=False)["sigma"].cpu().numpy()[U]


def windows(Z, ref=None):
    out = []
    for i in sorted(Z):
        x = np.asarray(Z[i], np.float64)[:, U] / sig
        n = min(len(x), len(ref[i])) if ref else len(x)
        for s in range(0, n - L + 1, L // 2):
            w = x[s : s + L]
            out.append(w - w.mean(0))
    return np.stack(out)


def spectra(W):
    F = np.fft.rfft(W, axis=1) / L  # [N,33,43]
    F[:, 1:-1] *= np.sqrt(2)
    return np.einsum("nfi,nfj->fij", F, F.conj()) / len(F)


def root(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.conj().T


def bound(S0, S1):
    r = 0.0
    for a, b in zip(S0, S1):
        q = root(a)
        r += np.trace(a).real + np.trace(b).real - 2 * np.trace(root(q @ b @ q)).real
    return r / len(U)


A = {i: np.asarray(x) for i, x in outputs(c, start, va).items()}
G = {i: np.asarray(va.targets[i]) for i in A}
W0 = windows(A)
S0, SG = spectra(W0), spectra(windows(G))


def var(S):
    return np.trace(S, axis1=1, axis2=2).real.sum() / len(U)


print(f"variance: rendering {var(S0):.3f}, real {var(SG):.3f}; shortest way rendering -> real {bound(S0, SG):.3f}", flush=True)
for n in names:
    B = outputs(c, n, va)
    keep = {i: B[i] for i in A if len(B[i]) == len(A[i])}
    a, b = windows({i: A[i] for i in keep}), windows(keep)
    Sa, Sb = spectra(a), spectra(b)
    print(f"{n:75s} variance {var(Sb):.3f} | way {((b - a) ** 2).mean():.3f} | shortest to the same moments {bound(Sa, Sb):.3f} | from there to real {bound(Sb, SG):.3f}", flush=True)
