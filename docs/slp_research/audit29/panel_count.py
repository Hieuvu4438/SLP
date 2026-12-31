"""Opens the keys of two blind panels, counts the sheet of the viewer and tells how the drawn clips compare with all clips. (CPU, validation)
usage: panel_count.py <sheet.md> <corpus> <panel 1> <panel 2>      names under outputs/slp_review; sheet rows `s1/clip_001` | **A** | level"""
import json
import os
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import kit
import numpy as np
from joblib import Parallel, delayed

from slp.evaluation.metrics import soke_protocol_scores

sheet, c, *panels = sys.argv[1:]
va = kit.split(c)
real, names = [np.asarray(t) for t in va.targets], [x["name"].replace("/", "__") for x in va.inputs]
pick = {(int(a), int(b)): (v.strip("* "), "rõ" in level) for a, b, v, level in re.findall(r"^\| `s(\d)/clip_(\d+)` \| ([^|]+) \| ([^|]+) \|", open(sheet).read(), re.M)}


def score(P, T):
    import torch
    torch.set_num_threads(1)
    r = soke_protocol_scores(P, T)
    return np.stack([r["jpe_body"], (r["jpe_lhand"] + r["jpe_rhand"]) / 2], 1)


total = np.zeros(3, int)
for s, name in enumerate(panels, 1):
    key = json.load(open(f"outputs/slp_review/{name}/key.json"))
    n, clear, right = np.zeros(3, int), np.zeros(2, int), []
    X = []
    for q in key["sources"]:
        z = np.load(q["path"])
        X.append([np.asarray(z[k]) for k in names])
    S = [np.concatenate(Parallel(8)(delayed(score)(x[k:k + 12], real[k:k + 12]) for k in range(0, len(x), 12))) for x in X]
    d = S[1] - S[0]
    rows = []
    for i, k in enumerate(key["clips"], 1):
        row, (v, sure) = k["val_row"], pick[s, i]
        rows.append(row)
        assert k["frames"][:2] == [len(X[k["A"]][row]), len(X[k["B"]][row])], "sides do not fit the predictions"
        if v not in "AB":
            n[2] += 1
            continue
        w = k[v]
        n[w] += 1
        clear[w] += sure
        right.append((d[row].mean() < 0) == (w == 1))
    total += n
    r = [sum(len(x[i]) for i in range(len(x))) / sum(map(len, real)) for x in X]
    print(f"{name}: control {n[0]} (clear {clear[0]}), pilot {n[1]} (clear {clear[1]}), tie {n[2]} | side A was the pilot in {sum(k['A'] for k in key['clips'])} of {len(rows)}")
    print(f"   pilot - control, Body Hands: drawn {d[rows].mean(0).round(3)}  all {d.mean(0).round(3)} | the pick agrees with the lower error in {sum(right)} of {len(right)} | length ratios {np.round(r, 3)}", flush=True)
print("total: control, pilot, tie", total)
