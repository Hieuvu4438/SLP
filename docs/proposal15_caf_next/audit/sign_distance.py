"""How far did an arm move towards its sign targets on validation clips? (CPU)

usage: sign_distance.py <corpus> <arm> [arm ...]     (`free` = V23, `gt` = reference)
Windows come from the reader aligned on the reference, moved to each output along the body DTW path.
Reports the training-loss distance to the nearest bank rendition, to the nearest verified one, and how
often a segment is closer to the mean of its own sign than to that of any other. The last three columns
use the learned metric of `SignModel` (full within-sign covariance over six phases).
"""
import sys

import numpy as np
import torch
from common import OUT, load, split
from recog import Reader, batched

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state
from methods.chereme_anchor_flow.ses.loss import GROUPS, SignLoss, group_distance, hand_seen, resample, sign_features
from methods.chereme_anchor_flow.ses.reader import ctc_windows
from slp.evaluation.metrics import dtw_path

c, *arms = sys.argv[1:]
torch.set_num_threads(6)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=False)
win = torch.load(f"outputs/chereme_anchor_flow/ses/{c}_windows.pt", map_location="cpu", weights_only=False)
L, V = (SignLoss(a, cache, win, torch.device("cpu")) for a in ("set", "clean"))
G = SignLoss("lda", cache, win, torch.device("cpu")).model
scale = torch.cat([(1 / L.var[i]).expand(b - a) for i, (a, b) in enumerate(GROUPS.values())]).sqrt()
rich = torch.tensor(L.count >= 12)
M = (L.mean * scale).flatten(1)
va = split(c)
d = torch.load(OUT / f"{c}_reader.pt", weights_only=False, map_location="cpu")
net = Reader(81, len(d["vocab"]), d.get("width", 384))
net.load_state_dict(d["state"])
net.eval()
ix = {g: k for k, g in enumerate(d["vocab"])}
kin = KinemaSMPLX().eval()
rng = np.random.default_rng(0)
ids = np.sort(rng.choice(len(va.inputs), min(500, len(va.inputs)), False))
Z = {a: None if a == "gt" else load(f"{c}_{a}") for a in arms}
out = {a: [] for a in arms}


@torch.no_grad()
def state(x):
    return extract_chereme_state(*kin.forward_soke(torch.as_tensor(np.asarray(x, np.float32))[None]))


for i in ids:
    g = va.inputs[i]["gloss"].split()
    if not all(q in ix for q in g):
        continue
    y = va.targets[i]
    with torch.no_grad():
        f = torch.as_tensor(np.asarray(batched(kin, [np.asarray(y, np.float32)])[0], np.float32))[None]
        lp, n = net(f, torch.ones(1, f.shape[1], dtype=torch.bool))
    w = ctc_windows(lp[0, : int(n[0])].numpy(), [ix[q] for q in g], len(y))
    if w is None:
        continue
    w = [(L.ix[q], a, b) for q, (a, b) in zip(g, w) if q in L.ix and rich[L.ix[q]]]
    if not w:
        continue
    sy = state(y)
    for arm in arms:
        sx = sy if arm == "gt" else state(Z[arm][i])
        a, b = dtw_path(torch.cdist(sx["body"][0].flatten(1), sy["body"][0].flatten(1)).numpy())
        seg = [(q, a[(b >= u) & (b < max(v, u + 1))]) for q, u, v in w]
        lab = torch.tensor([q for q, _ in seg])
        lo = torch.tensor([int(m.min()) for _, m in seg])
        hi = torch.tensor([max(int(m.max()) + 1, int(m.min()) + 2) for _, m in seg]).clamp_max(sx["body"].shape[1])
        x = resample(sign_features(sx), torch.zeros(len(seg), dtype=torch.long), torch.minimum(lo, hi - 1), hi)
        near = group_distance(x[:, None], L.bank[lab], L.bank_ok[lab], L.var).min(1).values
        ver = group_distance(x[:, None], V.bank[lab], V.bank_ok[lab], L.var).min(1).values
        D = torch.cdist((x * scale).flatten(1), M)
        D[:, ~rich] = float("inf")
        rank = (D < D.gather(1, lab[:, None])).sum(1)
        z = G.logits(x)
        at = G.place[lab]
        r2 = (z > z.gather(1, at[:, None])).sum(1)
        ce = torch.nn.functional.cross_entropy(z, at, reduction="none")
        out[arm] += list(zip(near.tolist(), ver.tolist(), (rank == 0).float().tolist(), (rank < 5).float().tolist(), (r2 == 0).float().tolist(), (r2 < 5).float().tolist(), ce.tolist()))
print(c, "segments", len(out[arms[0]]))
print(f"{'arm':10s} nearest  verified  own sign closest %  own sign in top 5 % | learned metric: closest %  top 5 %  loss   (temperature {G.temperature})")
for a in arms:
    o = np.array(out[a])
    print(f"{a:10s} {o[:, 0].mean():6.3f}   {o[:, 1].mean():6.3f}   {100 * o[:, 2].mean():8.1f}   {100 * o[:, 3].mean():14.1f}      | {100 * o[:, 4].mean():18.1f} {100 * o[:, 5].mean():10.1f} {o[:, 6].mean():7.2f}")
