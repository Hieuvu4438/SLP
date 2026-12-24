"""Does the geometric distance of the sign loss tell signs apart? (CPU)

usage: distance_id.py <corpus>
Real TRAIN segments of held-out clips are classified by the gloss of the nearest rendition in a bank
built from the other clips (up to 32 per gloss, glosses with >= 12 renditions). Variants reweight the
48 dimensions by a Fisher ratio (between-sign / within-sign variance) estimated on the bank clips only.
"""
import sys

import numpy as np
import torch

from methods.chereme_anchor_flow.ses.loss import GROUPS, SignLoss, resample, sign_features
from methods.chereme_anchor_flow.geometry import unpack_chereme_state

c = sys.argv[1]
torch.set_num_threads(6)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=False)
win = torch.load(f"outputs/chereme_anchor_flow/ses/{c}_windows.pt", map_location="cpu", weights_only=False)
n = len(cache["names"])
rng = np.random.default_rng(0)
_, txt = np.unique([" ".join(g) for g in win["gloss"]], return_inverse=True)  # hold out by gloss sentence
held = rng.random(txt.max() + 1)[txt] < 0.12
b = dict(win, windows=[[] if held[i] else w for i, w in enumerate(win["windows"])])
L = SignLoss("set", cache, b, torch.device("cpu"))
keep = torch.tensor(L.count >= 12)
sel = torch.where(keep)[0]
bank, ok = L.bank[sel], L.bank_ok[sel]
q, lab, okq = [], [], []
from methods.chereme_anchor_flow.ses.loss import hand_seen

for i in np.flatnonzero(held):
    r = [(g, a, z) for g, a, z in win["windows"][i] if g in L.ix and keep[L.ix[g]]]
    if not r:
        continue
    s = unpack_chereme_state(cache["state3d"][i][None].float())
    f = torch.cat((sign_features(s), s["activity"]), -1)
    T = f.shape[1]
    lo = torch.tensor([min(int(round(a * T)), T - 2) for _, a, _ in r])
    hi = torch.tensor([min(max(int(round(z * T)), int(l) + 2), T) for (_, _, z), l in zip(r, lo)])
    x = resample(f, torch.zeros(len(r), dtype=torch.long), lo, hi)
    q.append(x[..., :48]), okq.append(hand_seen(x[..., 48:])), lab.extend(L.ix[g] for g, _, _ in r)
q, okq, lab = torch.cat(q), torch.cat(okq), np.array(lab)
if len(q) > 3000:
    p = rng.choice(len(q), 3000, False)
    q, okq, lab = q[p], okq[p], lab[p]
m, var = L.mean[sel], L.var
within = (bank - m[:, None]).square().mean((0, 1, 2))
within_t = (bank - m[:, None]).square().mean((0, 1))
between_t = m.var(0)
between = between_t.mean(0)
base = torch.cat([torch.full((z - a,), 1.0) / var[i] for i, (a, z) in enumerate(GROUPS.values())])
W = {
    "loss as trained": base[None].expand(12, -1),
    "inverse within variance per dim": (1 / within)[None].expand(12, -1),
    "Fisher per dim": (between / within**2)[None].expand(12, -1),
    "Fisher per dim and time": between_t / within_t**2,
    "wrists only": base[None] * (torch.arange(48) < 6),
    "palms only": base[None] * ((torch.arange(48) >= 6) & (torch.arange(48) < 18)),
    "fingertips only": base[None] * (torch.arange(48) >= 18),
}
names = np.array(sel)
flat = bank.reshape(-1, 12, 48)
fok = ok.reshape(-1, 6)
wide = torch.cat([torch.full((z - a,), i) for i, (a, z) in enumerate(GROUPS.values())])
print(c, "held-out segments", len(q), "glosses", len(sel), "chance", round(100 / len(sel), 2), "majority", round(100 * np.bincount(lab).max() / len(lab), 1))
for k, w in W.items():
    w = w.expand(12, 48).float()
    own, top1, top5 = [], [], []
    s = w.sqrt()
    A, B = (q * s).reshape(len(q), -1), (flat * s).reshape(len(flat), -1)
    d = torch.cdist(A, B).square()
    d = d.reshape(len(q), len(sel), -1).min(-1).values
    r = d.argsort(1)
    hit = names[r[:, :5].numpy()] == lab[:, None]
    print(f"  nearest rendition, {k:34s} top-1 {100 * hit[:, 0].mean():5.1f}   top-5 {100 * hit.any(1).mean():5.1f}")
    C = (m * s).reshape(len(m), -1)
    r = torch.cdist(A, C).argsort(1)
    hit = names[r[:, :5].numpy()] == lab[:, None]
    print(f"  mean of the sign,  {k:34s} top-1 {100 * hit[:, 0].mean():5.1f}   top-5 {100 * hit.any(1).mean():5.1f}")
f = (between / within).numpy()
print("  Fisher ratio by group:", {g: round(float(f[a:z].mean()), 2) for g, (a, z) in GROUPS.items()})
