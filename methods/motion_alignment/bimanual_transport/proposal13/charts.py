"""Audit graphics from summary files and rendered val videos."""

import json
import numpy as np
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

here = Path(__file__).resolve().parent
root = Path("outputs/motion_alignment/bind/audit13/gallery")
series = ["how2sign", "phoenix", "csl"]
names = ["How2Sign", "PHOENIX", "CSL-Daily"]
navy = "#16334c"
teal = "#00786f"
red = "#ba491b"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.titleweight": "bold",
        "axes.titlecolor": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
stages = json.loads((here / "stages.json").read_text())
for j, ds in enumerate(series):
    ax = axes[j]
    arms = ["gt", "codec", "multi", "B", "base", "pred"]
    labels = ["GT", "Codec (GT)", "S1 đa ngữ", "S2 gốc", "S2 + base", "S2 + bind"]
    for i, arm in enumerate(arms):
        x = 100 * stages[ds][arm]["Lfast"][0]
        ax.barh(i, x, height=0.51, color=teal if i < 2 else red if i >= 3 else "#8495ac")
        ax.text(x + 2, i, f"{x:.1f}%", va="center")
    ax.set_yticks(range(len(arms)), labels)
    ax.set_title(names[j])
    ax.set_xlim(0, 119)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#eeeeee")
axes[0].invert_yaxis()
fig.suptitle(
    "Bao nhiêu clip có cổ tay trái di chuyển nhanh hơn cổ tay phải?", weight="bold", size=16
)
fig.text(
    0.5,
    0.88,
    "192 mẫu validation mỗi tập · tốc độ trung bình sau lọc · không suy ra tay thuận",
    ha="center",
)
fig.tight_layout(rect=[0, 0.03, 1, 0.86])
fig.savefig(here / "stages.png", dpi=165)
fig, axs = plt.subplots(3, 4, figsize=(14, 8.5), gridspec_kw={"width_ratios": [1.45, 1, 1, 1]})
for j, (ds, num) in enumerate(zip(series, [4, 3, 6])):
    key = f"{ds}_{num:02}"
    item = json.loads((root / "manifest.json").read_text())[key]
    cap = cv2.VideoCapture(str(root / (key + ".mp4")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(item["gt"], item["pred"]) // 2)
    _, img = cap.read()
    axs[j, 0].imshow(img[64:626, :, ::-1])
    axs[j, 0].set_axis_off()
    axs[j, 0].set_title(names[j] + "   #" + item["idx"] + "     GT   /   Bind")
    for k, lab in enumerate(["Cổ tay trái", "Cổ tay phải", "Khoảng cách hai cổ tay"]):
        ax = axs[j, k + 1]
        for arm, c in zip(["gt", "pred"], [teal, red]):
            z = np.load(root.parent / f"{ds}_{arm}.npz")
            i = int(item["idx"])
            off = sum(z["sizes"][:i])
            x = z["x"][off : off + z["sizes"][i]]
            val = (
                (x[:, 5 + k, 1] - x[:, 0, 1])
                if k < 2
                else np.linalg.norm(x[:, 5] - x[:, 6], axis=-1)
            )
            ax.plot(np.arange(len(x)) / item["fps"], val * 100, color=c, lw=1.8)
        ax.set_ylim((-80, 35) if k < 2 else (0, 85))
        ax.grid(color="#eeeeee")
        ax.tick_params(length=0)
        if j == 0:
            ax.set_title(lab)
        if j == 2:
            ax.set_xlabel("Giây")
fig.suptitle("So vị trí theo thời gian gốc của chuỗi đánh giá", weight="bold", size=16)
fig.text(
    0.5,
    0.924,
    "GT (xanh) và Sign Binding (cam) · chiều cao so với cổ và khoảng cách, đơn vị cm · không DTW",
    ha="center",
)
fig.tight_layout(rect=[0, 0, 1, 0.91])
fig.savefig(here / "cases.png", dpi=145)
