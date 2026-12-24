"""One controlled example per dataset, selected deterministically, plus aggregate audit."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from binding import features, cover, load, CACHE, HERE, DATA

navy = "#142e46"
teal = "#007c76"
red = "#c44726"
plt.rcParams.update(
    {
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.titleweight": "bold",
        "figure.facecolor": "#fafafa",
    }
)


def skeleton(ax, pose):
    p = (pose - pose[0]) * 100
    for h, color in enumerate([teal, red]):
        idx = [0, 1 + h, 3 + h, 5 + h]
        ax.plot(*p[idx, :2].T, "o-", color=color, lw=2.3, ms=3)
        hand = p[12 + 21 * h : 12 + 21 * (h + 1)]
        for j in range(5):
            ids = [0] + list(range(4 * j + 1, 4 * j + 5))
            ax.plot(*hand[ids, :2].T, color=color, lw=1.2)
            ax.scatter(*hand[ids[-1], :2], s=8, color=color)
    ax.scatter(*p[7:12, :2].T, color=navy, s=8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set(xlim=(-65, 65), ylim=(-85, 35))


fig, axes = plt.subplots(3, 3, figsize=(10, 10.6))
record = {}
names = ["PHOENIX", "CSL-Daily", "How2Sign"]
for row, ds in enumerate(DATA):
    gt, p = load(ds, "GT"), load(ds, "B")
    m = np.load(CACHE / f"{ds}_B_audit.npy")
    for i in np.argsort(np.abs(m[:, 5] - np.median(m[:, 5])), kind="stable"):
        ix, err, sep, same = cover(features(p[i]), features(gt[i]), True)
        candidates = np.where((sep.max(1) <= 1) & (same > 1))[0]
        if len(candidates):
            t = candidates[len(candidates) // 2]
            break
    a = ix[t]
    b = err[t, :, 0].argmin()
    c = err[t, :, 2].argmin()
    record[ds] = dict(
        index=int(i),
        gt=int(a),
        location=int(b),
        shape=int(c),
        best_max=float(same[t]),
        best_each=sep[t].tolist(),
        errors_at_location=err[t, b].tolist(),
        errors_at_shape=err[t, c].tolist(),
    )
    for col, (pose, j) in enumerate(zip([gt[i][a], p[i][b], p[i][c]], [a, b, c])):
        ax = axes[row, col]
        skeleton(ax, pose)
        ax.text(
            0.5,
            0.02,
            f"{names[row]}  ·  #{i}  ·  t = {j}" if col == 0 else f"t = {j}",
            ha="center",
            transform=ax.transAxes,
        )
        if row == 0:
            ax.set_title(
                ["Pose tham chiếu", "Gần vị trí cổ tay nhất", "Gần cấu hình ngón nhất"][col]
            )
fig.suptitle("Hai thời điểm khớp hai thuộc tính khác nhau", fontsize=18, weight="bold", y=0.99)
fig.text(
    0.5,
    0.946,
    "BiDiFlow  ·  validation  ·  cùng tỉ lệ trong mặt phẳng x–y  ·  trái (xanh) và phải (cam) theo người ký",
    ha="center",
)
fig.tight_layout(rect=[0, 0, 1, 0.935])
fig.savefig(HERE / "frames.png", dpi=160)
(HERE / "frames.json").write_text(json.dumps(record, indent=2))
fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
for i, ds in enumerate(DATA):
    tab = json.loads((HERE / f"{ds}.json").read_text())["arms"]
    ax = axs[i]
    for j, key in enumerate(["A4", "P5", "B", "B_freeze"]):
        data = tab[key]["mean"]
        ax.plot([data[5] * 100, data[4] * 100], [j, j], lw=3, color="#becad5")
        for k, c in [(4, red), (5, teal)]:
            v = data[k] * 100
            ax.scatter(v, j, s=70, color=c, zorder=3)
            ax.text(
                v, j + 0.27 if k == 4 else j - 0.27, f"{v:.1f}", ha="center", va="center", color=c
            )
    ax.set(
        yticks=range(4),
        yticklabels=["A4", "Planner 5", "BiDiFlow", "Giữ ngón"],
        xlim=(0, 43),
        ylim=(3.6, -0.6),
    )
    ax.set_title(names[i])
    ax.set_facecolor("#fafafa")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=navy)
    ax.grid(axis="x", color="#e5e9ed")
fig.suptitle(
    "Tỉ lệ mốc tham chiếu có thể khớp trong cửa sổ thời gian (%)", fontsize=16, weight="bold"
)
fig.text(
    0.5,
    0.865,
    "Xanh cùng một frame   •   Cam cho phép mỗi thuộc tính khớp ở một frame riêng",
    ha="center",
)
fig.tight_layout(rect=[0, 0, 1, 0.85])
fig.savefig(HERE / "coverage.png", dpi=155)
