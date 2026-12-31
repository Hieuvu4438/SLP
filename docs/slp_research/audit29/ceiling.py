"""How much of a clip does the sentence decide, at every speed, and how much of that do we read? (CPU, CSL-Daily: several people sign one sentence)

Ceiling: training clips, latent of the frozen codec, cosines over normalised time. Between the clips of two DIFFERENT people who sign the same sentence, the covariance
(people's own means taken away) over the variance = share that the sentence decides (with the time of the clip only normalised: a lower bound for fast parts).
Achieved: validation, share of the variance that Residual / the ridge explains; and the squared correlation, which forgives a wrong size.
"""
import re
from collections import defaultdict

import numpy as np
import torch
from scipy.fft import dct

KM = 24
D = "outputs/chereme_anchor_flow/v20/cache_caget/csl/"
T = torch.load(D + "train.pt", map_location="cpu", weights_only=True)


def coef(z, k=KM):
    q = dct(np.asarray(z, np.float64), axis=0, norm="forward")[:k]
    return np.pad(q, ((0, k - len(q)), (0, 0)))


Y = np.stack([coef(y.float().numpy()) for y in T["y"]])
who = np.array([re.search(r"_P(\d+)_", n).group(1) for n in T["names"]])
X = Y - Y.mean(0)
for p in np.unique(who):
    X[who == p] -= X[who == p].mean(0)
of = defaultdict(list)
for k, t in enumerate(T["texts"]):
    of[t].append(k)
S, parts = 0, {"trunk": slice(0, 32), "arms and hands": slice(32, 128)}
n = 0
for ks in of.values():
    ks = [k for i, k in enumerate(ks) if who[k] not in who[ks[:i]]]
    if len(ks) > 1:
        q = X[ks]
        s = q.sum(0)
        S = S + (s * s - (q * q).sum(0)) / (len(ks) - 1) / 1.0
        n += len(ks)
cov, var, raw = S / n, X.var(0), Y.var(0)
print(len(of), "sentences,", n, "clips of sentences with two or more people")
for t, d in parts.items():
    print(f"  {t:15s} decided by the sentence, % of the variance left when the person is known: " + " ".join(f"{100 * cov[k, d].sum() / var[k, d].sum():.0f}" for k in range(KM)))
    print(f"  {'':15s} the same, % of all variance                                        : " + " ".join(f"{100 * cov[k, d].sum() / raw[k, d].sum():.0f}" for k in range(KM)))
np.savez("/dev/shm/review29/ceiling_csl.npz", cov=cov, var=var, raw=raw)
