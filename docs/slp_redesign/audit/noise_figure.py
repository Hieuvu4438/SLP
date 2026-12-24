"""How much of a movement comes back by interpolation alone, for each way to place the noise of a flow. (CPU)

usage: noise_figure.py [out.png]      reads outputs/slp_redesign/noise_hides.json written by noise_hides.py
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kit import ROOT
from pace_figure import AXIS, BLUE, GREY, GRID, INK, SOFT, number

LINES = [("random, others 0.2", "Từng 2 khung, ngẫu nhiên\n(Self-Flow)"), ("1 sign, others 0.2", "Cả một dấu"), ("4 signs, others 0.2", "Bốn dấu liền nhau"), ("one", "Cả clip")]


def main(out="docs/slp_redesign/figures/nhieu_va_noi_suy.png"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})
    D = json.loads((ROOT / "noise_hides.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for a, (key, title) in zip(ax, (("phoenix/trunk and arms", "Thân và cánh tay"), ("phoenix/fingers", "Ngón tay"))):
        rows = {float(k): v for k, v in D[key]["rows"].items()}
        for name, label in LINES:
            x = [k for k in sorted(rows) if k > 0.2]
            y = [rows[k][name] for k in x]
            mine = name == "one"
            a.plot(x, y, "-", lw=2.4 if mine else 1.8, color=BLUE if mine else GREY, zorder=4 if mine else 3, solid_capstyle="round")
            a.plot(x, y, "o", ms=8, color=BLUE if mine else GREY, mec="white", mew=1.5, zorder=5 if mine else 4)
            a.annotate(label, (x[-1], y[-1]), (9, 0), textcoords="offset points", va="center", color=INK if mine else SOFT, fontweight="bold" if mine else "normal")
        a.set_title(title, color=INK, loc="left", fontsize=10.5, fontweight="bold")
        a.set_xlim(0.36, 1.32)
        a.set_ylim(-2, 100)
        a.set_xticks([0.4, 0.6, 0.8, 0.95])
        a.set_xlabel("Mức nhiễu của phần bị che (1 = chỉ còn nhiễu)", color=SOFT, loc="left")
        a.xaxis.set_major_formatter(lambda v, _: number(v, 2) if v == 0.95 else number(v))
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(AXIS)
        a.tick_params(colors=SOFT, length=0)
    ax[0].set_ylabel("Phần chuyển động khôi phục được\nchỉ nhờ nội suy, %", color=SOFT)
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
