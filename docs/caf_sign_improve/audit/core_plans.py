"""Plans whose signs are short cores around the moment where the evidence for the word peaks, with the way between two cores as an item. (CPU)

usage: core_plans.py <curves file> [half=6] [clash=4] [drop=0] [name=]        name: added to the names of the files
Writes outputs/caf_improve/plans/<corpus>_core.json and, as a control, <corpus>_peak.json: the same peaks, but every sign lasts
from half way to its neighbours, as in the plans used so far. If evidence.py has run: <corpus>_core_evidence.json, z of every item.
drop = 0.2: leave out the words that are signed least surely, together that share of all uses, in training and new sentences
(<corpus>_core20.json).
Also <corpus>_tile<name>_evidence.json: the same z for the items of the plans in use.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from ground import words_of
from kit import split
from link import place

from methods.articulator_flow.plans import GAP

k = dict(a.split("=") for a in sys.argv[2:])
half, clash, file = int(k.get("half", 6)), float(k.get("clash", 4)), Path(sys.argv[1])
c = file.name.split("_")[0]
d, old = torch.load(file, weights_only=False), json.load(open(f"outputs/caf_improve/plans/{c}.json"))
tr = split(c, "train")
text = {q["name"]: w for q, w in zip((tr.inputs[i] for i in range(len(tr.inputs))), words_of(c, tr))} if c == "how2sign" else {n: [g for g, *_ in q] for n, q in old["train"].items()}
rows = [q for q in d["train"] if len(q[0])]
sa = np.mean([a.astype(np.float32).std(1).mean() for _, _, a, _ in rows[:4000]])
sb = np.nanmean([b.astype(np.float32).std(1).mean() for _, _, _, b in rows[:4000]]) if c == "how2sign" else 1.0


def peaks(q, said):
    g, n, a, b = q
    row = {w: i for i, w in enumerate(g)}
    said = [w for w in said if w in row]
    if not said:
        return [], [], n, []
    A, B = a.astype(np.float32) / sa, b.astype(np.float32) / sb
    E = A - A.mean(1, keepdims=True) + np.nan_to_num(B - B.mean(1, keepdims=True))
    E = np.stack([np.convolve(np.pad(e, 1, "edge"), np.ones(3) / 3, "valid") for e in E])[[row[w] for w in said]]
    t = place(E, 99.0, clash)
    if null:
        smooth = np.stack([np.convolve(np.pad(e, 1, "edge"), np.ones(3) / 3, "valid") for e in a.astype(np.float32)])
        z = [(float(smooth[row[w], u]) - null[w][0]) / max(null[w][1], 1e-3) for w, u in zip(said, t)]
    else:
        z = [1.0] * len(said)
    return said, [min(n - 1, round((u + 0.5) * 4)) for u in t], n, z


f = Path(str(file).replace("_curves.pt", "_null.npz"))
null = {str(w): (float(m), float(s)) for w, m, s in zip(*(np.load(f)[k] for k in ("words", "mean", "sd")))} if f.exists() else {}
drop, out = float(k.get("drop", 0)), set()
if drop:
    use = {}
    for name, q in zip(d["names"], d["train"]):
        said, _, _, z = peaks(q, text[name])
        for w, v in zip(said, z):
            use.setdefault(w, []).append(v)
    order, total, seen = sorted(use, key=lambda w: np.mean(use[w])), sum(map(len, use.values())), 0
    for w in order:
        if seen + len(use[w]) > drop * total:
            break
        seen += len(use[w])
        out.add(w)
    big = sorted(out, key=lambda w: -len(use[w]))
    print(len(out), "words left out, most used:", big[:25])
core, peak, size, gaps, sure = {}, {}, [], [], {}
for name, q in zip(d["names"], d["train"]):
    said, at, n, z = peaks(q, [w for w in text[name] if w not in out])
    sure[name] = [v for j, u in enumerate(z) for v in ([u, 1.0] if j + 1 < len(z) else [u])]
    mid = [(u + v) / 2 for u, v in zip(at, at[1:])]
    lo = [max(t - half, m) for t, m in zip(at, [0, *mid])]
    hi = [min(t + half, m) for t, m in zip(at, [*mid, n])]
    core[name] = [z for j, w in enumerate(said) for z in ([w, lo[j] / n, hi[j] / n], [GAP, hi[j] / n, lo[j + 1] / n] if j + 1 < len(said) else None) if z]
    peak[name] = [[w, a / n, e / n] for w, a, e in zip(said, [max(0, at[0] - 12) if at else 0, *mid], [*mid, min(n, at[-1] + 12) if at else n])]
    size += [e - a for a, e in zip(lo, hi)]
    gaps += [a - e for a, e in zip(lo[1:], hi)]
lost = [n for n in old["train"] if n not in core]
print(f"{c}: {len(core)} clips, {len(lost)} without evidence keep their old plan; core {np.percentile(size, [5, 25, 50, 75, 95])} frames, gap {np.percentile(gaps, [5, 25, 50, 75, 95])}, gaps of nothing {np.mean(np.array(gaps) <= 0):.3f}")
between = lambda q: [z for j, w in enumerate(q) for z in ([GAP, w] if j else [w])]  # noqa: E731
old["val"] = [[w for w in q if w not in out] or q for q in old["val"]]
tail = k.get("name", "") + (f"{round(100 * drop)}" if drop else "")
Path(f"outputs/caf_improve/plans/{c}_core{tail}_evidence.json").write_text(json.dumps(sure))
tile = {n: [v for (g, *_), v in zip(core.get(n, []), sure.get(n, [])) if g != GAP] for n in old["train"]}
odd = [n for n, q in old["train"].items() if [g for g, *_ in q] != [g for g, *_ in core.get(n, []) if g != GAP]]
print(len(odd), "clips whose signs are not those of the plan in use: every sign counts the same there")
Path(f"outputs/caf_improve/plans/{c}_tile{tail}_evidence.json").write_text(json.dumps(tile | {n: [1.0] * len(old["train"][n]) for n in odd}))
for tag, train, val in (("peak", peak, old["val"]), ("core", core, [between(q) for q in old["val"]])):
    train = train | {n: old["train"][n] for n in lost}
    old["unseen"] = {t: between(q) if tag == "core" else q for t, q in old["unseen"].items()}
    assert set(train) == set(old["train"])
    Path(f"outputs/caf_improve/plans/{c}_{tag}{tail}.json").write_text(json.dumps(dict(train=train, unseen=old["unseen"], val=val), ensure_ascii=False))
