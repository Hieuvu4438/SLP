"""See regression to the mean: height of the right wrist over time, real motion against systems, and how far each system moves.

Left: one row per clip (picked by a fixed rule: the clips at the 10th, 50th and 90th percentile of the right hand's movement in
the REAL motion), wrist height over the neck in cm. Right numbers: movement of the wrist around its clip mean over that of the
real clip. A flat line where the real one goes up and down is a sign that was averaged away.
usage: traces.py <corpus> <out.png> <system>::<label> ...       systems as in parts.outputs; the last one is highlighted
"""

import sys

import kit
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from parts import outputs

c, out = sys.argv[1:3]
S = [a.split("::") for a in sys.argv[3:]]
va, fk = kit.split(c), kit.fk_model("cpu")


def wrist(x):
    b = kit.joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0].cpu().numpy()
    return 100 * (b[:, 6] - b[:, 0])


gt = [wrist(x) for x in va.targets]
move = np.array([np.sqrt(((w - w.mean(0)) ** 2).sum(1).mean()) for w in gt])
order = np.argsort(move)
ids = [int(order[round(q * (len(order) - 1))]) for q in (0.1, 0.5, 0.9)]
P = {n: outputs(c, s, va) for s, n in S}
W = {n: {i: wrist(p[i]) for i in sorted(p)} for n, p in P.items()}
for n, w in W.items():
    r = np.array([np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()) / move[i] for i, x in w.items()])
    low = np.array([move[i] for i in w]) < np.median(move)
    print(f"{c} {n:22s} right wrist movement / real: median {np.median(r):.2f}, calm clips {np.median(r[low]):.2f}, lively clips {np.median(r[~low]):.2f}, clips under half of the real movement {100 * (r < 0.5).mean():.0f} %")
fig, ax = plt.subplots(3, len(S), figsize=(3.6 * len(S), 6.6), sharey="row", squeeze=False)
for r, i in enumerate(ids):
    for k, (_, n) in enumerate(S):
        a = ax[r, k]
        a.plot(np.linspace(0, 1, len(gt[i])), gt[i][:, 1], color="#9a9a94", lw=2)
        a.plot(np.linspace(0, 1, len(W[n][i])), W[n][i][:, 1], color="#257de0", lw=2)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e8e8e4", lw=0.8)
        a.set_xticks([0, 1], ["đầu clip", "cuối clip"] if r == 2 else ["", ""])
        if r == 0:
            a.set_title(n, fontsize=11)
        if k == 0:
            a.set_ylabel(f"câu {i}, {('ít', 'vừa', 'nhiều')[r]} cử động\n(cm so với cổ)", fontsize=9)
fig.suptitle("Độ cao cổ tay phải theo thời gian: xám = người thật, xanh = mô hình", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(out, dpi=130, facecolor="white")
