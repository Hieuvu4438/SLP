"""Is meeting of the hands a property of the sign? (CPU, training clips, diagnosis)

For every use of a sign in the training clips: the smallest wrist distance held for 3 frames in its window. How much of "they meet"
(< 15 cm) does the sign itself say, judged by the other uses? And what does the mean pose of the uses do where the uses meet?
usage: meet_signs.py <corpus> [clips]
"""

import collections
import json
import sys

import kit
import numpy as np
import torch
from joblib import Parallel, delayed

c, many = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7000
tr = kit.split(c, "train")
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"]
ids = np.random.default_rng(0).permutation(len(tr.targets))[:many]


@torch.no_grad()
def uses(i):
    torch.set_num_threads(1)
    global FK
    if "FK" not in globals():
        FK = kit.fk_model("cpu")
    b = kit.joints(FK, torch.as_tensor(np.asarray(tr.targets[i], np.float32)))[0].numpy()[:, 5:7]
    d, out = 100 * np.linalg.norm(b[:, 0] - b[:, 1], axis=-1), []
    for g, s, e in f.get(tr.inputs[i]["name"], []):
        u, v = int(round(s * len(d))), int(round(e * len(d)))
        if v - u >= 6:
            w = b[np.linspace(u, v - 1, 6).round().astype(int)]
            out.append((g, i, min(max(d[k : k + 3]) for k in range(u, v - 2)), w[:, 0] - w[:, 1], w))
    return out


by = collections.defaultdict(list)
for q in Parallel(n_jobs=12, batch_size=16)(delayed(uses)(int(i)) for i in ids):
    for g, i, d, rel, w in q:
        by[g].append((d, rel, i, w))
by = {g: v for g, v in by.items() if len(v) >= 8}
d = np.concatenate([[q[0] for q in v] for v in by.values()])
yes = d < 15
others = np.concatenate([(sum(q[0] < 15 for q in v) - np.array([q[0] < 15 for q in v])) / (len(v) - 1) for v in by.values()])
print(f"{c}: {len(by)} signs, {len(d)} uses; hands meet in {100 * yes.mean():.0f} % of the uses")
print(f"  share of the other uses of the sign that meet: {100 * others[yes].mean():.0f} % where this one meets, {100 * others[~yes].mean():.0f} % where not; AUC {np.mean(np.random.default_rng(0).choice(others[yes], 200000) > np.random.default_rng(1).choice(others[~yes], 200000)) + 0.5 * np.mean(np.random.default_rng(0).choice(others[yes], 200000) == np.random.default_rng(1).choice(others[~yes], 200000)):.2f}")
for a, b in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
    s = [v for v in by.values() if a <= np.mean([q[0] < 15 for q in v]) < b]
    if s:
        m = [100 * np.linalg.norm(np.mean([q[1] for q in v], 0), axis=-1).min() for v in s]  # six phases of the mean of the uses
        o = [np.mean([100 * np.linalg.norm(q[1], axis=-1).min() for q in v]) for v in s]
        print(f"  signs that meet in {100 * a:.0f}-{min(100, 100 * b):.0f} % of their uses: {len(s):4d} signs, {sum(map(len, s)):6d} uses, {100 * sum(sum(q[0] < 15 for q in v) for v in s) / yes.sum():3.0f} % of all meetings; nearest wrists: single uses {np.average(o, weights=list(map(len, s))):.1f} cm, mean of the uses {np.average(m, weights=list(map(len, s))):.1f} cm")
