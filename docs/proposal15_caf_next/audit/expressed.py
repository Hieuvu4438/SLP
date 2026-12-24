"""How much of what makes a sign different from the average sign is present in each output? (CPU)

usage: expressed.py <corpus> <arm> [arm ...]     (`free` = V23, `gt` = reference)
For every annotated sign, project the segment's deviation from the grand mean on the deviation of the sign's
training mean: 1 = the sign is expressed as strongly as real signers do on average, 0 = nothing of it.
The rest of the deviation is split into size (relative to GT). A strong but wrong movement has low
expression and normal size; regression to the mean lowers both. Same windows as `sign_distance.py`.
"""
import sys

import numpy as np
import torch
from common import OUT, load, split
from recog import Reader, batched

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state
from methods.chereme_anchor_flow.ses.loss import GROUPS, SignLoss, resample, sign_features
from methods.chereme_anchor_flow.ses.reader import ctc_windows
from slp.evaluation.metrics import dtw_path

c, *arms = sys.argv[1:]
torch.set_num_threads(6)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=False)
win = torch.load(f"outputs/chereme_anchor_flow/ses/{c}_windows.pt", map_location="cpu", weights_only=False)
L = SignLoss("own", cache, win, torch.device("cpu"))
rich = L.count >= 12
n = torch.tensor(L.count).float()[:, None, None]
grand = (L.mean * n).sum(0) / n.sum()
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
rows = {a: [] for a in arms}
clip = []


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
        lp, m = net(f, torch.ones(1, f.shape[1], dtype=torch.bool))
    w = ctc_windows(lp[0, : int(m[0])].numpy(), [ix[q] for q in g], len(y))
    w = [(L.ix[q], a, b) for q, (a, b) in zip(g, w or []) if q in L.ix and rich[L.ix[q]]]
    if not w:
        continue
    clip += [i] * len(w)
    sy = state(y)
    for arm in arms:
        sx = sy if arm == "gt" else state(Z[arm][i])
        a, b = dtw_path(torch.cdist(sx["body"][0].flatten(1), sy["body"][0].flatten(1)).numpy())
        seg = [(q, a[(b >= u) & (b < max(v, u + 1))]) for q, u, v in w]
        lab = torch.tensor([q for q, _ in seg])
        lo = torch.tensor([int(q.min()) for _, q in seg])
        hi = torch.tensor([max(int(q.max()) + 1, int(q.min()) + 2) for _, q in seg]).clamp_max(sx["body"].shape[1])
        x = resample(sign_features(sx), torch.zeros(len(seg), dtype=torch.long), torch.minimum(lo, hi - 1), hi) - grand
        t = L.mean[lab] - grand
        rows[arm].append(torch.stack([torch.stack(((x * t)[..., p:q].sum((1, 2)), t[..., p:q].square().sum((1, 2)), x[..., p:q].square().sum((1, 2)))) for p, q in GROUPS.values()]))
clip = np.array(clip)
u, cl = np.unique(clip, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[cl] for _ in range(1000)]).astype(float)
R = {a: torch.cat(rows[a], 2).numpy() for a in arms}
print(c, "signs", len(clip), "| expressed share of the sign [95% CI over clips] and size against GT")
print(f"{'arm':10s}" + "".join(f"{k:>25s}" for k in GROUPS))
for a in arms:
    s = f"{a:10s}"
    for k in range(6):
        p, t, x = R[a][k]
        b = (W @ p) / (W @ t)
        s += f"  {p.sum() / t.sum():.2f} [{np.quantile(b, .025):.2f},{np.quantile(b, .975):.2f}] {np.sqrt(x.sum() / R['gt'][k][2].sum()):.2f}"
    print(s)
