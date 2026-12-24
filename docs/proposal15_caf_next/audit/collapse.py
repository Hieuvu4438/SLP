"""Does every sign get its own time in the generated clip? (CPU)

usage: collapse.py <corpus> <arm> [arm ...]     (`free` = V23)
Reference windows (reader aligned on the reference) are carried to the output along the body DTW path, as
the sign loss does in training. Reported per sign: frames in the output relative to the reference window,
share of signs squeezed below 40 % of it, share whose output window overlaps the previous one by more
than half, and how often the sign is recognised in each case (learned metric and reader).
"""
import sys

import numpy as np
import torch
from common import OUT, load, split
from recog import Reader, align, batched, decode

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state
from methods.chereme_anchor_flow.ses.loss import SignLoss, resample, sign_features
from methods.chereme_anchor_flow.ses.reader import ctc_windows
from slp.evaluation.metrics import dtw_path

c, *arms = sys.argv[1:]
torch.set_num_threads(6)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=False)
win = torch.load(f"outputs/chereme_anchor_flow/ses/{c}_windows.pt", map_location="cpu", weights_only=False)
L = SignLoss("lda", cache, win, torch.device("cpu"))
G = L.model
va = split(c)
d = torch.load(OUT / f"{c}_reader.pt", weights_only=False, map_location="cpu")
net = Reader(81, len(d["vocab"]), d.get("width", 384))
net.load_state_dict(d["state"])
net.eval()
ix = {g: k for k, g in enumerate(d["vocab"])}
kin = KinemaSMPLX().eval()
rng = np.random.default_rng(0)
ids = np.sort(rng.choice(len(va.inputs), min(400, len(va.inputs)), False))
Z = {a: load(f"{c}_{a}") for a in arms}
rows = {a: [] for a in arms}


@torch.no_grad()
def state(x):
    return extract_chereme_state(*kin.forward_soke(torch.as_tensor(np.asarray(x, np.float32))[None]))


@torch.no_grad()
def heard(x):
    f = torch.as_tensor(np.asarray(batched(kin, [np.asarray(x, np.float32)])[0], np.float32))[None]
    lp, n = net(f, torch.ones(1, f.shape[1], dtype=torch.bool))
    lp = lp[0, : int(n[0])].numpy()
    p = lp.argmax(-1)
    return lp, [int(k) for t, k in enumerate(p) if k and (t == 0 or p[t - 1] != k)]


for i in ids:
    g = va.inputs[i]["gloss"].split()
    if not all(q in ix for q in g):
        continue
    y = va.targets[i]
    w = ctc_windows(heard(y)[0], [ix[q] for q in g], len(y))
    if w is None:
        continue
    sy = state(y)
    for arm in arms:
        x = Z[arm][i]
        sx = state(x)
        a, b = dtw_path(torch.cdist(sx["body"][0].flatten(1), sy["body"][0].flatten(1)).numpy())
        good = set(align(heard(x)[1], [ix[q] for q in g])[1])
        last = None
        f = sign_features(sx)
        for k, (q, (u, v)) in enumerate(zip(g, w)):
            m = a[(b >= u) & (b < max(v, u + 1))]
            s, e = int(m.min()), int(m.max()) + 1
            over = 0.0 if last is None else max(0, min(e, last[1]) - max(s, last[0])) / (e - s)
            last = (s, e)
            hit = np.nan
            if q in L.ix and G.place[L.ix[q]] >= 0:
                e2 = min(max(e, s + 2), f.shape[1])
                z = G.logits(resample(f, torch.zeros(1, dtype=torch.long), torch.tensor([min(s, e2 - 2)]), torch.tensor([e2])))
                hit = float(z.argmax(1) == G.place[L.ix[q]])
            rows[arm].append(((e - s) / max(1, v - u), over, k in good, hit))
print(c, "signs", len(rows[arms[0]]))
for a in arms:
    o = np.array(rows[a], float)
    t, over, good, hit = o.T
    sq, ov = t < 0.4, over > 0.5
    bad = sq | ov
    f = lambda k: f"{100 * np.nanmean(good[k]):5.1f} / {100 * np.nanmean(hit[k]):5.1f}"
    print(f"{a:12s} median width {np.median(t):.2f}  squeezed {100 * sq.mean():4.1f}%  shares its time {100 * ov.mean():4.1f}%  either {100 * bad.mean():4.1f}%"
          f" | recognised (reader / metric): own time {f(~bad)}, squeezed or shared {f(bad)}")
