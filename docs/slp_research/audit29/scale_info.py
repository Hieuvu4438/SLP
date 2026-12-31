"""Does the slow part of real signing tell the fast part of the hands? (CPU; learned on training clips, R2 on validation; diagnosis with real clips only)

Latents of the frozen codec, 6.25 tokens/s; slow = cosines of the clip below 1 Hz. Reader: ridge on inputs + random tanh features, strength chosen on
held-out training clips. This is what a coarse-to-fine flow could pass on from scale to scale at best, as far as this reader sees it.
usage: scale_info.py [corpus ...]
"""
import sys

import numpy as np
import torch
from scipy.fft import dct, idct

HZ, RATE, W, TOK, FEAT = 1.0, 6.25, 4, 45000, 2500
S = {"body": slice(0, 32), "wrists": slice(32, 64), "left hand": slice(64, 96), "right hand": slice(96, 128)}


def split(z):
    q = dct(z, axis=0, norm="ortho")
    slow = q * ((np.arange(len(z)) * RATE / (2 * len(z))) < HZ)[:, None]
    slow = idct(slow, axis=0, norm="ortho")
    return slow, z - slow


def window(z):
    p = np.pad(z, ((W, W), (0, 0)), mode="edge")
    return np.concatenate([p[k:k + len(z)] for k in range(2 * W + 1)], 1)


def clips(c, s, rng):
    V = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/{s}.pt", map_location="cpu", weights_only=True, mmap=True)
    out, n = [], 0
    for i in rng.permutation(len(V["y"])):
        z = V["y"][int(i)].float().numpy()
        if len(z) < 10:
            continue
        out.append(split(z))
        n += len(z)
        if n > TOK:
            break
    return out


def r2(tr, va, rng, dims=192):
    """tr, va: lists of (input [T, d], target [T, e]) per clip"""
    X, Y = (np.concatenate([p[k] for p in tr]).astype(np.float32) for k in (0, 1))
    Xv, Yv = (np.concatenate([p[k] for p in va]).astype(np.float32) for k in (0, 1))
    m, my = X.mean(0), Y.mean(0)
    w, U = np.linalg.eigh(np.cov((X - m).T))
    P = U[:, ::-1][:, :dims] / np.sqrt(w[::-1][:dims] + 1e-4)
    R, b = rng.normal(size=(min(dims, P.shape[1]), FEAT)) / np.sqrt(dims) * 1.5, rng.uniform(-1, 1, FEAT)

    def f(A):
        A = (A - m) @ P
        return np.concatenate((A, np.tanh(A @ R + b)), 1).astype(np.float32)
    F, Fv = f(X), f(Xv)
    cut = int(sum(len(p[0]) for p in tr[: int(0.85 * len(tr))]))
    fm = F[:cut].mean(0)
    G, H = (F[:cut] - fm).T @ (F[:cut] - fm), (F[:cut] - fm).T @ (Y[:cut] - my)
    e, Q = np.linalg.eigh(G.astype(np.float64))
    best = min((float(((F[cut:] - fm) @ (Q @ ((Q.T @ H) / (e + a)[:, None])) - (Y[cut:] - my)).__pow__(2).mean()), a) for a in 10.0 ** np.arange(0, 7))
    B = Q @ ((Q.T @ H) / (e + best[1])[:, None])
    return 1 - (((Fv - fm) @ B + my - Yv) ** 2).sum() / ((Yv - my) ** 2).sum(), best[1]


for c in sys.argv[1:] or ("phoenix", "csl", "how2sign"):
    rng = np.random.default_rng(0)
    tr, va = clips(c, "train", rng), clips(c, "val", rng)
    var = {k: [np.mean([np.mean((p[j][:, s] - p[j][:, s].mean(0)) ** 2) for p in va]) for j in (0, 1)] for k, s in S.items()}
    print(f"\n{c}: {len(tr)} training clips, {len(va)} validation clips; share of the variance inside a clip above {HZ:g} Hz: "
          + "  ".join(f"{k} {v[1] / sum(v):.2f}" for k, v in var.items()), flush=True)
    body, rest = slice(0, 64), slice(64, 128)  # body and wrists | both hands
    pick = lambda j, s: (lambda p: p[j][:, s])  # noqa: E731
    for name, x, y in (
        ("fast of the hands <- slow of all          (the question)", lambda p: window(p[0]), pick(1, rest)),
        ("fast of body and wrists <- slow of all", lambda p: window(p[0]), pick(1, body)),
        ("size of the fast part, per stream <- slow of all", lambda p: window(p[0]),
         lambda p: np.stack([np.log(np.sqrt((p[1][:, s] ** 2).mean(1)) + 1e-3) for s in S.values()], 1)),
        ("fast of the hands <- fast of body and wrists   (control)", lambda p: window(p[1][:, body]), pick(1, rest)),
        ("slow of the hands <- slow of body and wrists   (control)", lambda p: window(p[0][:, body]), pick(0, rest)),
    ):
        r, a = r2([(x(p), y(p)) for p in tr], [(x(p), y(p)) for p in va], rng)
        print(f"   {name:68s} R2 {r:+.3f}   ridge {a:g}", flush=True)
