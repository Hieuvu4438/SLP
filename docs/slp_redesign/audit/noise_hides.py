"""How much of a sign can be restored from its noisy surroundings alone, without knowing which sign it is? (CPU, no network)

The movement of a clip around its mean posture is taken as a Gaussian process with the autocovariance measured on training
clips. The best linear estimate then gives the share of the variance that smoothing and interpolation restore, for
  one     the same noise level everywhere
  random  a quarter of the steps of 2 frames at the higher noise level, the others at the lower one (Self-Flow); on the noisier steps
  n signs n whole signs in a row at the higher noise level, all around them at the lower one (Semantic Self-Flow); on these signs
What cannot be restored in this way has to come from the condition: it is where a flow model learns to use the plan.
usage: noise_hides.py <corpus> ...
"""

import json
import sys

import numpy as np
from kit import ROOT, pack

SIZE, LEVELS = 128, (0.2, 0.4, 0.6, 0.8, 0.95)  # frames of the window; noise levels, 1 = noise only


def covariance(d, u, clips=1500, lag=SIZE):
    """autocovariance of the movement around the clip mean over all channels in u, as a share of the variance"""
    rng, s, k = np.random.default_rng(0), np.zeros(lag), np.zeros(lag)
    n = np.diff(d["off"])
    for i in rng.permutation(np.flatnonzero(n >= 48))[:clips]:
        a = int(d["off"][i])
        x = d["X"][a : a + n[i]][:, u].numpy().astype(np.float64)
        x -= x.mean(0)
        f = np.fft.rfft(x, 2 * len(x), axis=0)
        r = np.fft.irfft((f * f.conj()).sum(1), 2 * len(x))[: min(lag, len(x))]
        s[: len(r)] += r
        k[: len(r)] += len(x) - np.arange(len(r))
    r = s / np.maximum(k, 1)
    return r / r[0]


def restored(K, level, here):
    """share of the variance of the frames `here` that the best linear estimate restores; level [T] noise, 1 = nothing is seen"""
    t = 1 - level
    seen = t > 1e-3
    N = ((level[seen] / t[seen]) ** 2) * np.eye(seen.sum())
    A = K[np.ix_(here, seen)]
    return float(np.mean(np.einsum("ij,ij->i", A @ np.linalg.inv(K[np.ix_(seen, seen)] + N), A) / np.diag(K)[here]))


def main(*corpora):
    out, rng = {}, np.random.default_rng(1)
    for c in corpora:
        d = pack(c)
        dur = np.array([e - a for w in d["windows"] for _, a, e in w if e - a >= 4]) if "windows" in d else np.array([12])
        L = int(np.median(dur))
        print(f"\n== {c}: a sign lasts {L} frames (median)")
        for part, u in (("trunk and arms", slice(0, 30)), ("fingers", slice(30, 120))):
            r = covariance(d, u)
            K = r[np.abs(np.arange(SIZE)[:, None] - np.arange(SIZE))]
            w, V = np.linalg.eigh(K)
            K = (V * np.maximum(w, 1e-8)) @ V.T  # the estimate is not exactly a covariance
            K /= np.sqrt(np.outer(np.diag(K), np.diag(K)))
            mid = np.arange(SIZE // 2 - L // 2, SIZE // 2 - L // 2 + L)
            rows = {}
            for high in LEVELS:
                T = {"one": restored(K, np.full(SIZE, high), mid)}
                for low in (0.2, 0.5):
                    if low >= high:
                        continue
                    z = []
                    for _ in range(20):
                        m = np.repeat(rng.random(SIZE // 2) < 0.25, 2)
                        h = np.flatnonzero(m & (np.abs(np.arange(SIZE) - SIZE // 2) < 32))
                        if len(h):
                            z.append(restored(K, np.where(m, high, low), h))
                    T[f"random, others {low}"] = float(np.mean(z))
                    for run in (1, 2, 3, 4):
                        a, level = SIZE // 2 - run * L // 2, np.full(SIZE, low)
                        level[a : a + run * L] = high
                        T[f"{run} sign{'s' * (run > 1)}, others {low}"] = restored(K, level, np.arange(a, a + run * L))
                rows[high] = {k: round(100 * v, 1) for k, v in T.items()}
                print(f"  {part}, noise {high}: " + " | ".join(f"{k} {v}" for k, v in rows[high].items()), flush=True)
            out[f"{c}/{part}"] = dict(frames=L, half=int(np.argmax(r < 0.5)), rows=rows)
            print(f"  {part}: autocorrelation falls below 0.5 after {np.argmax(r < 0.5)} frames")
    (ROOT / "noise_hides.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
