"""Can a low-capacity learned metric tell signs apart better than the plain geometric distance? (CPU)

usage: metric_id.py <corpus>
Same held-out test as distance_id.py: TRAIN segments of held-out sentences, classified by the nearest
rendition (or the mean) of every gloss with >= 12 renditions. The metrics are linear maps of the same
geometry (wrists, palm axes, fingertips), estimated on the bank clips only:
  plain       one scale per articulator group (the loss as trained)
  whiten      inverse of the full within-sign covariance over the 48 dimensions
  whiten+time same, over 48 dimensions x 4 phases of the sign
  lda-k       leading k directions of between-sign versus within-sign covariance (48 x 4)
"""
import sys

import numpy as np
import torch

from methods.chereme_anchor_flow.geometry import unpack_chereme_state
from methods.chereme_anchor_flow.ses.loss import GROUPS, SignLoss, hand_seen, resample, sign_features

c = sys.argv[1]
torch.set_num_threads(6)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=False)
win = torch.load(f"outputs/chereme_anchor_flow/ses/{c}_windows.pt", map_location="cpu", weights_only=False)
rng = np.random.default_rng(0)
_, txt = np.unique([" ".join(g) for g in win["gloss"]], return_inverse=True)
held = rng.random(txt.max() + 1)[txt] < 0.12


def segments(pick):
    """Every windowed segment of the picked clips: [N, 12, 48], gloss, signer. Unseen hands become NaN."""
    seg, lab, who = [], [], []
    for i in np.flatnonzero(pick):
        r = win["windows"][i]
        if not r:
            continue
        s = unpack_chereme_state(cache["state3d"][i][None].float())
        f = torch.cat((sign_features(s), s["activity"]), -1)
        n = f.shape[1]
        lo = torch.tensor([min(int(round(a * n)), n - 2) for _, a, _ in r])
        hi = torch.tensor([min(max(int(round(z * n)), int(l) + 2), n) for (_, _, z), l in zip(r, lo)])
        x = resample(f, torch.zeros(len(r), dtype=torch.long), lo, hi)
        ok = hand_seen(x[..., 48:])
        x = x[..., :48].clone()
        for k, (a, b) in enumerate(GROUPS.values()):
            x[..., a:b][~ok[:, k]] = float("nan")
        seg.append(x), lab.extend(g for g, _, _ in r), who.extend([win["signer"][i]] * len(r))
    return torch.cat(seg), np.array(lab), np.array(who)


X, g, who = segments(~held)
Q, h, _ = segments(held)
u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
keep = u[cnt >= 12]
ix = {k: i for i, k in enumerate(keep)}
m = np.isin(g, keep)
X, g = X[torch.tensor(m)], torch.tensor([ix[k] for k in g[m]])
m = np.isin(h, keep)
Q, h = Q[torch.tensor(m)], torch.tensor([ix[k] for k in h[m]])
if len(Q) > 3000:
    p = torch.tensor(rng.choice(len(Q), 3000, False))
    Q, h = Q[p], h[p]
grand = torch.nanmean(X, (0, 1))
X, Q = [torch.where(z.isnan(), grand, z) for z in (X, Q)]
C = len(keep)
n = torch.bincount(g, minlength=C).float()
print(c, "bank", len(X), "test", len(Q), "signs", C, "chance", round(100 / C, 2), "most frequent", round(100 * float(torch.bincount(h).max()) / len(h), 1), flush=True)


def stats(x):
    mu = torch.zeros(C, x.shape[1]).index_add_(0, g, x) / n[:, None]
    r = x - mu[g]
    w = r.T @ r / (len(x) - C)
    d = mu - (mu * n[:, None]).sum(0) / n.sum()
    return mu, w, (d * n[:, None].sqrt()).T @ (d * n[:, None].sqrt()) / n.sum()


def root_inverse(w, shrink):
    w = (1 - shrink) * w + shrink * torch.diag(torch.diagonal(w))
    e, v = torch.linalg.eigh(w.double())
    return (v * e.clamp_min(1e-8).rsqrt()).float()


def report(name, x, q):
    d = torch.cdist(q, x)
    best = torch.full((len(q), C), float("inf")).scatter_reduce_(1, g.expand(len(q), -1), d, "amin")
    mu = torch.zeros(C, x.shape[1]).index_add_(0, g, x) / n[:, None]
    dm = torch.cdist(q, mu)
    out = [f"{name:16s}"]
    for z in (best, dm):
        r = z.argsort(1)[:, :5] == h[:, None]
        out.append(f"top-1 {100 * r[:, 0].float().mean():5.1f} top-5 {100 * r.any(1).float().mean():5.1f}")
    print("  " + out[0], "| nearest rendition", out[1], "| mean", out[2], flush=True)


def phases(z, k):
    return z.reshape(len(z), k, 12 // k, 48).mean(2).flatten(1)


var = torch.stack([(X - (torch.zeros(C, 12, 48).index_add_(0, g, X) / n[:, None, None])[g]).square().mean((0, 1))[a:b].sum() for a, b in GROUPS.values()])
w = torch.cat([(1 / var[i]).expand(b - a) for i, (a, b) in enumerate(GROUPS.values())]).sqrt()
report("plain", (X * w).flatten(1), (Q * w).flatten(1))
_, W, _ = stats(X.flatten(0, 1)) if False else (None, None, None)
r = X - (torch.zeros(C, 12, 48).index_add_(0, g, X) / n[:, None, None])[g]
W = torch.einsum("nti,ntj->ij", r, r) / (12 * (len(X) - C))
A = root_inverse(W, 0.05)
report("whiten", (X @ A).flatten(1), (Q @ A).flatten(1))
for k in (4, 6):
    x, q = phases(X, k), phases(Q, k)
    mu, W, B = stats(x)
    A = root_inverse(W, 0.1)
    report(f"whiten+time {k}", x @ A, q @ A)
    e, v = torch.linalg.eigh((A.T @ B @ A).double())
    for d in (16, 32, 64, 128):
        P = A @ v[:, -d:].float()
        report(f"lda-{d} time {k}", x @ P, q @ P)
