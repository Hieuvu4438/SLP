"""Curves of fair.py: DTW-JPE of every system against the size of its movements and against the length of its clips.
usage: fair_plot.py <output.png> <our output> [label]      reads outputs/caf_improve/fair.jsonl"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE = "#1f2328", "#6b7280", "#e6e8eb", "#257de0"
out, ours, label = sys.argv[1], sys.argv[2], (sys.argv[3:] or ["Ours"])[0]
rows = [json.loads(q) for q in open("outputs/caf_improve/fair.jsonl")]
corpora = [c for c in ("phoenix", "csl", "how2sign") if any(r["corpus"] == c for r in rows)]
TITLE = dict(phoenix="PHOENIX-2014T", csl="CSL-Daily", how2sign="How2Sign")
systems = [("MaDiS", "MaDiS", "#8a8f98", "s"), ("SignNMFlow", "SignNMFlow", "#b4b8bf", "^"), (ours, label, BLUE, "o")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(len(corpora), 4, figsize=(13, 2.9 * len(corpora) + 0.7), squeeze=False)
for i, c in enumerate(corpora):
    for j, (value, way) in enumerate((v, w) for w in ("size", "length") for v in ("body", "hand")):
        a = ax[i, j]
        for name, text, colour, mark in systems:
            q = [r for r in rows if r["corpus"] == c and r["name"] == name and (r["length_by"] == 1 if way == "size" else r["size_by"] == 1)]
            if not q:
                continue
            x = lambda r: (r["left"] + r["right"]) / 2 if way == "size" else r["length"]
            q.sort(key=x)
            a.plot([x(r) for r in q], [r[value] for r in q], color=colour, lw=2, zorder=3 if name == ours else 2, solid_capstyle="round")
            own = next(r for r in q if r["size_by"] == r["length_by"] == 1)  # the output as it is
            a.plot(x(own), own[value], mark, color=colour, ms=9, mec="white", mew=2, zorder=5, label=text)
        a.axvline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(length=0)
        a.set_title(f"{TITLE[c]}: {value.capitalize()}", loc="left", fontsize=10, color=INK)
        if i == len(corpora) - 1:
            a.set_xlabel("size of the wrist movements (1 = real)" if way == "size" else "total clip length (1 = real)")
        if j == 0:
            a.set_ylabel("DTW-JPE, lower is better")
handles, texts = ax[0, 0].get_legend_handles_labels()
fig.legend(handles, texts, loc="upper left", bbox_to_anchor=(0.045, 1.0), ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
fig.savefig(out, dpi=140, facecolor="white")
