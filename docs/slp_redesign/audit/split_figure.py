"""Distance to the reference against the pace of the hands, for three ways to use one and the same transport (PHOENIX pilot). (CPU)

usage: split_figure.py [out.png]      reads the logs of fast_part.py and mix_ways.py in outputs/slp_redesign/logs
"""

import ast
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kit import ROOT
from pace_figure import AXIS, BLUE, GREY, GRID, INK, SOFT, number

NET = r"noise\[task=carry,parts=arms,pairs=held,place=random,feat=[\d.]+\]"
OTHERS, LIFT = {"MaDiS": (0.49, 5.19, 6.94), "SignNMFlow": (0.67, 5.17, 6.98)}, (0.692, 4.644, 6.405)  # sections 2 and 3.12 of doc 03


def rows(log):
    """{name: (pace, body, hand)}"""
    out, last = {}, None
    for line in (ROOT / "logs" / log).read_text().splitlines():
        line = line.strip()
        if line.startswith("{'corpus'"):
            last = ast.literal_eval(line)
        elif line.startswith("{'fgd'") and last:
            out[last["name"]] = (ast.literal_eval(line)["pace"], last["body"], last["hand"])
    return out


def curve(found, pattern):
    r = [(float(k.group(1)), v) for n, v in found.items() if (k := re.fullmatch(pattern, n))]
    return sorted(r)


def main(out="docs/slp_redesign/figures/tach_cham_nhanh.png"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})
    split = curve(rows("fast_part.log") | rows("fast_part2.log"), NET + r" fast ([\d.]+)")
    way = curve(rows("mix_self.log"), NET + r" ways ([\d.]+),lift,[\d.]+")
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    for a, k, title in ((ax[0], 1, "Thân và cánh tay (DTW-JPE Body, cm)"), (ax[1], 2, "Bàn tay (DTW-JPE Hand, cm)")):
        a.plot([v[0] for _, v in way], [v[k] for _, v in way], "-o", lw=2, ms=8, color=GREY, mec="white", mew=1.5, zorder=3)
        a.plot([v[0] for _, v in split], [v[k] for _, v in split], "-o", lw=2, ms=8, color=BLUE, mec="white", mew=1.5, zorder=4)
        for f, v in split:
            if f in (0, 0.3, 0.5, 1, 2, 3):
                a.annotate(f"{f:g} Hz".replace(".", ",") if f else "0 (tất cả)", (v[0], v[k]), ((9, -9) if f < 2 else (4, -15)) if f else (8, 7), textcoords="offset points", color=INK, fontweight="bold" if f == 1 else None, zorder=2, bbox=dict(fc="white", ec="none", pad=1))
        for f, v in way:
            if f in (0.5, 0.75):
                a.annotate({0.5: "1/2", 0.75: "3/4"}[f] + " đường", (v[0], v[k]), (-9, 5), textcoords="offset points", color=SOFT, ha="right")
        for n, v in OTHERS.items():
            a.plot(v[0], v[k], "o", ms=8, color="white", mec=GREY, mew=1.8, zorder=3)
            a.annotate(n, (v[0], v[k]), (0, -17), textcoords="offset points", color=SOFT, ha="center")
        a.plot(LIFT[0], LIFT[k], "D", ms=8, color=GREY, mec="white", mew=1.5, zorder=3)
        a.axvline(1, color=SOFT, lw=1.2, ls=(0, (6, 4)), zorder=1)
        a.set_xlim(0.42, 1.12)
        a.margins(y=0.11)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(AXIS)
        a.tick_params(colors=SOFT, length=0)
        a.xaxis.set_major_formatter(lambda v, _: number(v))
        a.yaxis.set_major_formatter(lambda v, _: number(v))
        a.set_title(title, color=INK, loc="left", fontsize=10, fontweight="bold")
        a.set_xlabel("Nhịp tay so với người thật (đường đứt = người thật)", color=SOFT)
    keys = (("o", 2, BLUE, "chỉ lấy phần vận chuyển nhanh hơn f"), ("o", 2, GREY, "đi một phần đường, mọi tần số như nhau"), ("D", 0, GREY, "chỉ khuếch đại bản vẽ (3.12)"))
    fig.legend(handles=[plt.Line2D([], [], marker=m, ms=8, lw=w, color=c, mec="white", label=t) for m, w, c, t in keys], loc="upper left", ncol=3, frameon=False, labelcolor=INK, bbox_to_anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=170)


if __name__ == "__main__":
    main(*sys.argv[1:])
