"""Is the rendition nearest to V23's output a poor example of the sign? (CPU)

usage: nearest_bias.py <corpus>
Every bank rendition gets a leave-one-out identity rank: how many other glosses have a mean closer to it
than the mean of its own gloss (itself removed). Then V23 segments on TRAIN sentences pick their nearest
rendition as the training loss does, and the pick is compared with a random rendition of the same gloss.
"""
import sys

import numpy as np
import torch
from common import load, split

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state, unpack_chereme_state
from methods.chereme_anchor_flow.ses.loss import GROUPS, SignLoss, group_distance, resample, sign_features

c = sys.argv[1]
torch.set_num_threads(6)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=False)
win = torch.load(f"outputs/chereme_anchor_flow/ses/{c}_windows.pt", map_location="cpu", weights_only=False)
L = SignLoss("set", cache, win, torch.device("cpu"))
scale = torch.cat([torch.full((z - a,), 1.0) / L.var[i] for i, (a, z) in enumerate(GROUPS.values())]).sqrt()
cnt = torch.tensor(L.count).float()
rich = torch.where(cnt >= 12)[0]
M = (L.mean[rich] * scale).reshape(len(rich), -1)
rank = torch.full(L.bank.shape[:2], -1)
for j, g in enumerate(rich.tolist()):
    e = L.bank[g]
    d = torch.cdist((e * scale).reshape(len(e), -1), M)
    loo = (L.mean[g] * cnt[g] - e) / (cnt[g] - 1)
    own = ((e - loo) * scale).reshape(len(e), -1).norm(dim=-1)
    d[:, j] = own
    rank[g] = (d < own[:, None]).sum(1)
tr = split(c, "train")
where = {n: i for i, n in enumerate(cache["names"])}
z = load(f"{c}_train300")
kin = KinemaSMPLX().eval()
out = []
for i, x in z.items():
    k = where.get(tr.inputs[i]["name"])
    if k is None or not L.win[k]:
        continue
    y = np.asarray(tr.targets[i], np.float32)
    with torch.no_grad():
        sx, sy = (extract_chereme_state(*kin.forward_soke(torch.as_tensor(np.asarray(q, np.float32))[None])) for q in (x, y))
    from slp.evaluation.metrics import dtw_path
    a, b = dtw_path(torch.cdist(sx["body"][0].flatten(1), sy["body"][0].flatten(1)).numpy())
    f = sign_features(sx)
    row = [(L.ix[g], u * len(y), v * len(y)) for g, u, v in L.win[k] if L.count[L.ix[g]] >= 12]
    seg = []
    for g, u, v in row:
        m = a[(b >= u) & (b < max(v, u + 1))]
        if len(m):
            seg.append((g, int(m.min()), max(int(m.max()) + 1, int(m.min()) + 2)))
    if not seg:
        continue
    g = torch.tensor([s[0] for s in seg])
    q = resample(f, torch.zeros(len(seg), dtype=torch.long), torch.tensor([s[1] for s in seg]), torch.tensor([s[2] for s in seg]))
    d = group_distance(q[:, None], L.bank[g], L.bank_ok[g], L.var)
    v, n = d.min(1)
    r = rank[g]
    dm = torch.cdist((q * scale).reshape(len(q), -1), M).argsort(1)
    hit = (rich[dm[:, 0]] == g).float()
    for t in range(len(g)):
        good = r[t] == 0
        out.append((float(r[t, n[t]] == 0), float(good.float().mean()), float(r[t, n[t]]), float(r[t].float().median()), float(v[t]),
                    float(d[t][good].min()) if good.any() else np.nan, float(hit[t]), float(good.any())))
o = np.array(out)
print(c, "V23 segments", len(o), "| V23 segment itself nearest to its own sign mean: %.1f %%" % (100 * o[:, 6].mean()))
print("  rendition is nearest to its own sign mean (leave-one-out): picked %.1f %%, random %.1f %%" % (100 * o[:, 0].mean(), 100 * o[:, 1].mean()))
print("  median number of other signs closer: picked %.0f, random %.0f" % (np.median(o[:, 2]), np.median(o[:, 3])))
print("  distance to pick %.3f, to the nearest clean rendition %.3f; glosses with a clean rendition %.1f %%" % (o[:, 4].mean(), np.nanmean(o[:, 5]), 100 * o[:, 7].mean()))
