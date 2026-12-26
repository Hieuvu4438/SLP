"""DTW-JPE against the pace of the hands, one panel per corpus and part. (CPU)

A distance to the reference rewards hands that hardly move, so two systems can only be compared at the same pace. Grey =
other systems, blue = one trained network of ours, from the rendering (left) to the transported motion (right); in between,
only movement faster than 2, 1.5, 1 and 0.5 Hz is transported.
usage: pace_figure.py [out.png]      reads outputs/slp_redesign/final_<corpus>.json written by final.py
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kit import ROOT

NAME = dict(phoenix="PHOENIX-2014T", csl="CSL-Daily", how2sign="How2Sign")
BLUE, GREY, INK, SOFT, GRID, AXIS = "#257de0", "#8a8a8a", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OTHER = ["MaDiS", "SignNMFlow", "V23"]
CURVE = ["no transport", "PRR f2", "PRR f1.5", "PRR", "PRR f.5", "PRR f0"]  # labels in final_<corpus>.json
LEFT, ABOVE, BELOW = ((-9, -3), "right"), ((0, 9), "center"), ((0, -17), "center")  # offset in points, alignment
PLACE = {("phoenix", "body", "SignNMFlow"): ABOVE, ("phoenix", "hand", "SignNMFlow"): ABOVE, ("csl", "body", "V23"): BELOW, ("csl", "hand", "SignNMFlow"): ABOVE}  # others: LEFT


def number(v, k=1):
    return f"{v:.{k}f}".replace(".", ",")


def main(out="docs/slp_redesign/figures/dtw_theo_nhip.png"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})
    have = [c for c in NAME if "PRR" in json.loads((ROOT / f"final_{c}.json").read_text())]
    fig, ax = plt.subplots(2, len(have), figsize=(3.4 * len(have), 6.2), sharex=True, squeeze=False)
    for j, c in enumerate(have):
        T = json.loads((ROOT / f"final_{c}.json").read_text())
        for i, part in enumerate(("body", "hand")):
            a = ax[i, j]
            for k in OTHER:
                a.plot(T[k]["pace"], T[k][part], "o", ms=8, color=GREY, mec="white", mew=1.5, zorder=3)
                at, side = PLACE.get((c, part, k), LEFT)
                a.annotate(k, (T[k]["pace"], T[k][part]), at, textcoords="offset points", color=SOFT, ha=side)
            x, y = [T[k]["pace"] for k in CURVE if k in T], [T[k][part] for k in CURVE if k in T]
            a.plot(x, y, "-", lw=2, color=BLUE, zorder=4, solid_capstyle="round")
            a.plot(x, y, "o", ms=5, color=BLUE, mec="white", mew=1, zorder=5)
            for k, name, at in (("PRR", "PRR", (4, -17)), ("PRR f0", "PRR, 0 Hz", (-10, 10))):
                left = (c, part, k) == ("csl", "hand", "PRR f0")
                a.plot(T[k]["pace"], T[k][part], "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=6)
                a.annotate(name, (T[k]["pace"], T[k][part]), *([(-12, -4)] if left else [at]), textcoords="offset points", color=INK, fontweight="bold", ha="right" if left else "center")
            v = [T[k][part] for k in OTHER] + y
            pad = 0.18 * (max(v) - min(v))
            a.set_ylim(min(v) - 1.4 * pad, max(v) + pad)
            a.set_xlim(0.2, 1.12)
            a.axvline(1, color=SOFT, lw=1.2, ls=(0, (6, 4)), zorder=1)
            a.grid(color=GRID, lw=0.8)
            a.set_axisbelow(True)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(AXIS)
            a.tick_params(colors=SOFT, length=0)
            a.xaxis.set_major_formatter(lambda v, _: number(v))
            a.yaxis.set_major_formatter(lambda v, _: number(v))
            if i == 0:
                a.set_title(NAME[c], color=INK, loc="left", fontsize=10.5, fontweight="bold")
            if j == 0:
                a.set_ylabel(("DTW-JPE thân" if part == "body" else "DTW-JPE bàn tay") + " (thấp là tốt)", color=SOFT)
        ax[1, j].set_xlabel("Nhịp tay so với người thật (= 1)", color=SOFT)
    fig.tight_layout(w_pad=2.0, h_pad=1.4)
    fig.savefig(out, dpi=170, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
