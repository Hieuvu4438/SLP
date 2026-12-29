"""Which CSL clips lose most by the wrong plan, and which lose although the plan is right? (CPU, validation) -> table of IDs, fixed rule, no choice by eye"""
import json
import sys
from collections import Counter

import kit
import numpy as np
from fast import body_hands, pairs
from kin import load

va = kit.split("csl")
own, orc = (json.load(open(f"outputs/caf_improve/plans/csl{k}.json"))["val"] for k in ("", "_oracle"))
o, b, h, ids = load("csl", "GT")
S = {}
for n in ("caf:anchor_residual", "caf:anchor_residual_oracle", "caf:own_residual"):
    p, x, y, i = load("csl", n)
    S[n] = body_hands(pairs(x, y, p, b, h, o, np.arange(len(i)), np.arange(len(i)))) / np.diff(o)[:, None] * 100
gain = (S["caf:anchor_residual"] - S["caf:anchor_residual_oracle"]).sum(1)
f1 = np.array([2 * sum((Counter(a) & Counter(c)).values()) / max(1, len(a) + len(c)) for a, c in zip(own, orc)])
s = S["caf:own_residual"].sum(1)
print("share of clips with plan F1 = 1:", round(float((f1 == 1).mean()), 3), "| cost per frame there", S["caf:own_residual"][f1 == 1].mean(0).round(2), "elsewhere", S["caf:own_residual"][f1 < 1].mean(0).round(2))
for lo, hi in ((0, .4), (.4, .6), (.6, .8), (.8, 1.01)):
    m = (f1 >= lo) & (f1 < hi)
    print(f"   F1 {lo:.1f}-{min(hi, 1):.1f}: {m.sum():4d} clips, cost/frame own {S['caf:anchor_residual'][m].mean(0).round(2)}, true plan {S['caf:anchor_residual_oracle'][m].mean(0).round(2)}")
for lab, k in (("most lost by the plan", np.argsort(-gain)[:4]), ("plan nearly right, yet worst", [i for i in np.argsort(-s) if f1[i] >= .8][:4])):
    print(lab)
    for i in k:
        print(f"   {i:4d} {va.inputs[i]['name']} frames {o[i + 1] - o[i]} cost/frame {S['caf:own_residual'][i].round(1)} with true plan {S['caf:anchor_residual_oracle'][i].round(1)} | {va.inputs[i]['text']} | plan {own[i]} | script {orc[i]}")
