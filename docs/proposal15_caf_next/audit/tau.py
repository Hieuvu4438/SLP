"""Temperature of the relative sign loss, from TRAIN only. (CPU)   usage: tau.py <corpus>

Held-out TRAIN segments (by sentence) are scored by the nearest verified rendition of every sign, bank
built from the other sentences. The temperature with the lowest cross-entropy is used in training.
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
b = dict(win, windows=[[] if held[i] else w for i, w in enumerate(win["windows"])])
for arm in ("set", "clean"):
    L = SignLoss(arm, cache, b, torch.device("cpu"))
    sel = torch.where(torch.tensor(L.count >= 12))[0]
    at = {int(g): k for k, g in enumerate(sel)}
    q, lab = [], []
    for i in rng.permutation(np.flatnonzero(held))[:500]:
        r = [(at[L.ix[g]], a, z) for g, a, z in win["windows"][i] if g in L.ix and L.ix[g] in at]
        if r:
            f = sign_features(unpack_chereme_state(cache["state3d"][i][None].float()))
            T = f.shape[1]
            lo = torch.tensor([min(int(round(a * T)), T - 2) for _, a, _ in r])
            hi = torch.tensor([min(max(int(round(z * T)), int(l) + 2), T) for (_, _, z), l in zip(r, lo)])
            q.append(resample(f, torch.zeros(len(r), dtype=torch.long), lo, hi))
            lab += [k for k, _, _ in r]
    q, lab = torch.cat(q), torch.tensor(lab)
    B, ok = L.bank[sel], L.bank_ok[sel]
    D = torch.zeros(len(q), B.shape[0] * B.shape[1])
    for i, (a, z) in enumerate(GROUPS.values()):
        e = torch.cdist(q[..., a:z].flatten(1), B[..., a:z].flatten(0, 1).flatten(1)).square() / 12 / L.var[i]
        D += torch.where(ok.reshape(-1, 6)[:, i][None], e, torch.ones(())) / 6
    D = D.view(len(q), len(B), -1).min(-1).values
    nll = {t: float(torch.nn.functional.cross_entropy(-D / t, lab)) for t in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)}
    print(c, arm, "segments", len(q), "signs", len(B), "top-1 %.1f" % (100 * float((D.argmin(1) == lab).float().mean())), {t: round(v, 3) for t, v in nll.items()})
