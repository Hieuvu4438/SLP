"""Does the planner know which of its signs are wrong, and what does a wrong plan cost? (CPU, CSL validation; true glosses, diagnosis only)

A planned sign counts as right if it is in the true signs of the clip, written in the names of the network (oracle_plan.py).
usage: plan_trust.py"""

import json
from collections import Counter

import numpy as np

c = "csl"
rec = json.load(open("outputs/runs/prr_final_csl/plan_render_refine/seed0_20261224-200108-094816/plans.json"))
val = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
true = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
assert [r["signs"] for r in rec] == val
p, ok, clip = [], [], []
for i, (r, t) in enumerate(zip(rec, true)):
    left = Counter(t)
    for g, q in zip(r["signs"], r["p"]):
        p.append(q)
        ok.append(left[g] > 0)
        left[g] -= ok[-1]
        clip.append(i)
p, ok, clip = np.array(p), np.array(ok), np.array(clip)
rank = p.argsort().argsort()
auc = (rank[ok].mean() - (ok.sum() - 1) / 2) / (~ok).sum()
print(f"{len(p)} planned signs, {100 * ok.mean():.1f} % right; AUC of the planner's probability {auc:.3f}")
for a, b in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
    k = (p >= a) & (p < b)
    print(f"  p in [{a}, {min(b, 1)}): {100 * k.mean():4.1f} % of the signs, {100 * ok[k].mean():.1f} % right")


def wer(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        o, d[0] = d.copy(), i
        for j, y in enumerate(b, 1):
            d[j] = min(o[j] + 1, d[j - 1] + 1, o[j - 1] + (x != y))
    return d[-1] / max(1, len(b))


W = np.array([wer(a, b) for a, b in zip(val, true)])
P = np.array([p[clip == i].mean() if (clip == i).any() else 0 for i in range(len(val))])
load = lambda n: dict(np.load(f"outputs/caf_improve/pred/{c}_{n}_clips.npz"))
S = {n: load(n) for n in ("anchor_plain", "anchor_anchor", "anchor_residual", "anchor_residual_oracle")}
print(f"\nclips: error rate of the plan {W.mean():.3f}; correlation with the mean probability {np.corrcoef(W, P)[0, 1]:.2f}")
for title, q, edges in (("error rate of the plan", W, (-1, 0.001, 0.25, 0.5, 0.75, 9)), ("mean probability", P, np.quantile(P, [0, 0.2, 0.4, 0.6, 0.8, 1]) + np.array([-1, 0, 0, 0, 0, 1]))):
    print(f"\nby {title}:   clips | Hand: without a plan (plain), anchors, residual, residual with the true signs | Body: plain, residual, true")
    for a, b in zip(edges, edges[1:]):
        k = (q > a) & (q <= b)
        h = [S[n]["hand"][k].mean() for n in S]
        y = [S[n]["body"][k].mean() for n in ("anchor_plain", "anchor_residual", "anchor_residual_oracle")]
        d = (S["anchor_residual"]["hand"] - S["anchor_plain"]["hand"])[k]
        print(f"   ({a:5.2f}, {b:5.2f}]  {k.sum():4d} | " + " ".join(f"{v:.3f}" for v in h) + " | " + " ".join(f"{v:.3f}" for v in y) + f"   residual - plain {d.mean():+.3f} ± {d.std() / k.sum() ** 0.5:.3f}")
