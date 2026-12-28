"""Distance to the reference against the share of signs that can be read, systems beside signals of known content (validation).

usage: known_figure.py <file.png>     numbers from known_scores.py and Scorer (outputs/slp_redesign/scores.jsonl)
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT, GREY, BLUE = "#1f2328", "#6b7280", "#8b949e", "#257de0"
SYSTEMS = {"sys_MaDiS": "MaDiS", "sys_SignNMFlow": "SignNMFlow", "anchor_residual": "bản đã báo cáo", "dat_v1": "dat_v1"}
CONTROLS = {"ctl_caf:known_damp25": "clip gốc, còn 25 % biên độ", "ctl_caf:known_still": "đứng yên", "ctl_caf:known_wrong": "người thật ký câu khác"}
PLACE = {  # offset of a label in points, side
    ("csl", "người thật khác, cùng câu"): (0, -17, "center"),
    ("csl", "dat_v1"): (9, -3, "left"), ("csl", "bản đã báo cáo"): (-9, 3, "right"), ("phoenix", "bản đã báo cáo"): (-9, -4, "right"),
    ("phoenix", "MaDiS"): (9, -6, "left"), ("csl", "đứng yên"): (9, -3, "left"), ("csl", "người thật ký câu khác"): (0, 9, "center"),
    ("phoenix", "người thật ký câu khác"): (0, 9, "center"), ("csl", "clip gốc, còn 25 % biên độ"): (0, 9, "center"),
    ("phoenix", "clip gốc, còn 25 % biên độ"): (0, 9, "center"), ("phoenix", "đứng yên"): (0, 9, "center"),
}

rows = {}
for line in open("outputs/slp_redesign/scores.jsonl"):
    r = json.loads(line)
    rows[r["corpus"], r["name"]] = r
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK})
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
for ax, c, title in zip(axes, ("csl", "phoenix"), ("CSL-Daily", "PHOENIX-2014T")):
    top = rows[c, "ctl_GT"]["judge"]
    ax.axhline(top, color=GREY, lw=1, ls=(0, (4, 3)))
    ax.text(8.9, top + 1.2, f"clip gốc: {top:.0f} %".replace(".", ","), color=SOFT, fontsize=8)
    points = [(rows[c, k]["hand"], rows[c, k]["judge"], v, k in SYSTEMS) for k, v in (SYSTEMS | CONTROLS).items()]
    if c == "csl":
        points.append((6.286, 70.4, "người thật khác, cùng câu", False))  # 560 clips, known_scores.py
    for x, y, name, made in points:
        own = name == "dat_v1"
        ax.scatter(x, y, s=62, zorder=3, facecolor=(BLUE if own else GREY) if made else "white", edgecolor=BLUE if own else GREY, linewidth=1.6)
        dx, dy, side = PLACE.get((c, name), (9, -3, "left"))
        ax.annotate(name, (x, y), (dx, dy), textcoords="offset points", ha=side, color=INK if own else SOFT, fontsize=8.5, fontweight="bold" if own else "normal")
    ax.set(title=title, xlabel="DTW-JPE bàn tay (thấp hơn = gần clip gốc hơn)", xlim=(3.6, 11.6), ylim=(-3, 79))
    ax.title.set(fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", color="#e5e7eb", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#d0d7de")
axes[0].set_ylabel("ký hiệu đọc được (%)")
fig.text(0.008, 0.012, "Chấm đặc: hệ thống. Chấm rỗng: tín hiệu đã biết nội dung. Validation, một hạt giống.", color=SOFT, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=2.5)
fig.savefig(sys.argv[1], dpi=170, facecolor="white")
