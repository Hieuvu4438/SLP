"""Error against closeness to real motion, for every system (validation). Best is the lower left corner.

One panel per corpus and column (Body, Hand): x = Frechet distance to real motion in the features of the frozen reader (lively.py),
y = DTW-JPE. The blue line joins the settings of our network, from the most accurate to the most human; a grey line, if given, is the
other way to get there.
usage: real_plot.py <output.png> <label of the grey line> <corpus>:<output>=<label>,...[:<output>,...] [...]
       outputs as in outputs/caf_improve/pred without the corpus; the part after the second colon is the grey line"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE, GREY = "#1f2328", "#6b7280", "#e6e8eb", "#257de0", "#8a8f98"
TITLE = dict(phoenix="PHOENIX-2014T", csl="CSL-Daily", how2sign="How2Sign")
OTHERS = (("MaDiS", "MaDiS", "s"), ("SignNMFlow", "SignNMFlow", "^"), ("V23", "V23", "D"))
out, grey, *curves = sys.argv[1:]
score = {(r["corpus"], r["name"]): r for r in map(json.loads, open("outputs/slp_redesign/scores.jsonl"))}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(2, len(curves), figsize=(5.2 * len(curves), 7.2), squeeze=False)
for j, q in enumerate(curves):
    c, ours, *rest = q.split(":")
    real = json.load(open(f"outputs/slp_redesign/lively_{c}.json"))
    at = lambda n: (real[f"caf:{n}"]["fgd_judge"], score[c, n])  # noqa: B023, E731
    line = [(*at(n.split("=")[0]), n.split("=")[1]) for n in ours.split(",")]
    for i, k in enumerate(("body", "hand")):
        a = ax[i, j]
        for n, text, mark in OTHERS:
            x, y = real[n]["fgd_judge"], (score.get((c, f"sys_{n}")) or score[c, n])[k]
            a.plot(x, y, mark, color=GREY, ms=8, mec="white", mew=1.5, zorder=3)
            a.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points", va="center", color=MUTED, fontsize=8.5)
        if rest:
            other = [at(n) for n in rest[0].split(",")]
            a.plot([x for x, _ in other], [r[k] for _, r in other], "-o", color=GREY, lw=1.5, ms=6, mec="white", mew=1.2, zorder=3)
            x, r = other[len(other) // 2]
            a.annotate(grey, (x, r[k]), xytext=(8, 5), textcoords="offset points", color=MUTED, fontsize=8.5)
        a.plot([x for x, *_ in line], [r[k] for _, r, _ in line], "-o", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, zorder=4, solid_capstyle="round")
        for q, (x, r, text) in enumerate(line):
            a.annotate(text, (x, r[k]), xytext=(9, 2) if q == 0 else (-7, -9), textcoords="offset points", ha="left" if q == 0 else "right", va="center", color=INK, fontsize=8.5)
        a.set_xscale("log")
        a.set_xticks([t for t in (5, 10, 20, 50, 100, 200, 300)], labels=["5", "10", "20", "50", "100", "200", "300"])
        a.minorticks_off()
        a.margins(x=0.16, y=0.12)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(length=0)
        a.set_title(f"{TITLE[c]}: {k.capitalize()}", loc="left", fontsize=10, color=INK)
        if i:
            a.set_xlabel("distance to real motion (Fréchet, log scale), lower is better")
        if j == 0:
            a.set_ylabel("DTW-JPE, lower is better")
fig.tight_layout()
fig.savefig(out, dpi=140, facecolor="white")
