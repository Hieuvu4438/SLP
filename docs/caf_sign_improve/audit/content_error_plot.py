"""Content against error, one panel per corpus: what every system pays in Hand DTW-JPE for the signs that can be read.

Points of the other systems come from outputs/slp_redesign/final_<corpus>.json, those of our method and of its variants (same
networks, another decision at generation) from the logs of outputs/dat/collect.py. usage: content_error_plot.py <png>
"""

import ast
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREY, INK, MUTED = "#257de0", "#8a8a86", "#1f1f1d", "#6b6b67"
LOGS = Path("outputs/dat/logs")
OTHERS = {"MaDiS": "MaDiS", "SignNMFlow": "SignNMFlow", "V23": "V23", "caf:anchor_residual": "residual", "caf:known_damp25": "real clip at 25 % amplitude", "caf:known_still": "still pose"}
VARIANTS = {"mean": "mean only", "bare": "no transport", "nohold": "slow part free", "drawsigner": "one signer drawn", "usual": "usual clearness", "drawshape": "hand shape drawn"}
PLACE = {}  # (corpus, label) -> offset in points and alignment, set after looking at the picture


def ours(name, corpus):
    line = [x for x in (LOGS / f"{name}_{corpus}_collect.log").read_text().splitlines() if x.startswith("{'corpus'")][-1]
    r = ast.literal_eval(re.sub(r"np\.float\d*\(([^)]*)\)", r"\1", line))
    return r["hand"], (r["judge"] + r["reader"]) / 2


def panel(ax, corpus, title, prefix, main):
    rows = {r["system"]: r for r in json.loads(Path(f"outputs/slp_redesign/final_{corpus}.json").read_text())}

    def name(x, y, text, color, weight="normal"):
        dx, dy, ha = PLACE.get((corpus, text), (7, 0, "left"))
        ax.annotate(text, (x, y), (dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5, color=color, fontweight=weight)

    real = rows["GT"]["signs"]
    ax.axhline(real, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"real clips {real:.0f} %", (1, real), (-4, 5), xycoords=("axes fraction", "data"), textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    for key, label in OTHERS.items():
        if key in rows:
            x, y = rows[key]["hand"], rows[key]["signs"]
            ax.scatter(x, y, s=44, color=GREY, marker="x" if "known" in key else "o", linewidths=1.6, zorder=3)
            name(x, y, label, INK)
    for key, label in VARIANTS.items():
        x, y = ours(f"{prefix}_{key}", corpus)
        ax.scatter(x, y, s=30, facecolor="white", edgecolor=BLUE, linewidths=1.4, zorder=3)
        name(x, y, label, MUTED)
    x, y = ours(main, corpus)
    ax.scatter(x, y, s=80, color=BLUE, edgecolor="white", linewidths=1.5, zorder=4)
    name(x, y, "ours", INK, "bold")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Hand DTW-JPE (lower is nearer to the reference)", fontsize=9, color=MUTED)
    ax.set_ylim(-3, 78)
    ax.grid(color="#e8e8e4", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5, colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def main(out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    panel(axes[0], "phoenix", "PHOENIX-2014T", "m", "dat_v2")
    panel(axes[1], "csl", "CSL-Daily", "v2m", "dat_v2")
    axes[0].set_ylabel("signs of the sentence that a reader finds (%)", fontsize=9, color=MUTED)
    fig.text(0.01, 0.005, "Validation, predicted lengths, one seed. Hollow: our networks with one decision changed at generation (PHOENIX: variants of dat_v1).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=170, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
