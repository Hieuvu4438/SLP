"""Error against closeness to real motion, for every system (validation). Best is the lower left corner.

One panel per corpus and column (Body, Hand): x = Frechet distance to real motion in the features of the frozen reader (lively.py),
y = DTW-JPE. The line joins the settings of our network, from the most accurate to the most human.
usage: real_plot.py <output.png> <corpus>:<output>,<output>,... [...]      outputs as in outputs/caf_improve/pred without the corpus"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE = "#1f2328", "#6b7280", "#e6e8eb", "#257de0"
TITLE = dict(phoenix="PHOENIX-2014T", csl="CSL-Daily", how2sign="How2Sign")
OTHERS = (("MaDiS", "MaDiS", "s"), ("SignNMFlow", "SignNMFlow", "^"), ("V23", "V23", "D"))
out, *curves = sys.argv[1:]
score = {(r["corpus"], r["name"]): r for r in map(json.loads, open("outputs/slp_redesign/scores.jsonl"))}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(2, len(curves), figsize=(4.4 * len(curves), 6.4), squeeze=False)
for j, q in enumerate(curves):
    c, ours = q.split(":")
    real = json.load(open(f"outputs/slp_redesign/lively_{c}.json"))
    line = [(real[f"caf:{n}"]["fgd_judge"], score[c, n]) for n in ours.split(",")]
    for i, k in enumerate(("body", "hand")):
        a = ax[i, j]
        for n, text, mark in OTHERS:
            x, y = real[n]["fgd_judge"], (score.get((c, f"sys_{n}")) or score[c, n])[k]
            a.plot(x, y, mark, color="#8a8f98", ms=8, mec="white", mew=1.5, zorder=3)
            a.annotate(text, (x, y), xytext=(0, 8), textcoords="offset points", ha="center", color=MUTED, fontsize=8.5)
        a.plot([x for x, _ in line], [r[k] for _, r in line], "-o", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, zorder=4, solid_capstyle="round")
        x, r = line[0]
        a.annotate("Ours: accurate", (x, r[k]), xytext=(0, -15), textcoords="offset points", ha="center", color=INK, fontsize=8.5)
        if len(line) > 1:
            x, r = line[-1]
            a.annotate("human-like", (x, r[k]), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=8.5)
        a.set_xlim(left=0)
        a.margins(x=0.12, y=0.18)
        a.set_xlim(left=0)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(length=0)
        a.set_title(f"{TITLE[c]}: {k.capitalize()}", loc="left", fontsize=10, color=INK)
        if i:
            a.set_xlabel("distance to real motion (Fréchet), lower is better")
        if j == 0:
            a.set_ylabel("DTW-JPE, lower is better")
fig.tight_layout()
fig.savefig(out, dpi=140, facecolor="white")
