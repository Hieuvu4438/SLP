"""How much of the motion do names of signs explain, for different names of the same clips? Training clips only, CPU.

The form of a name = mean of its uses in clips of other sentences (none: the mean motion), six phases, latents of the codec.
Explained = 1 - error of the form / error of the mean motion, over the uses of names; the same tokens are judged for all files
(those inside a window of every file), so that files with longer or shorter windows can be compared.
usage: name_worth.py <corpus> <name>=<file of windows> ...     a file is {clip: [[name, start, end], ...]} or has a part `train`
"""

import json
import sys

import torch

from methods.articulator_flow.prototypes import read_phases

c, files = sys.argv[1], dict(a.split("=") for a in sys.argv[2:])
P = 6
d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
Y, text = [y.float() for y in d["y"]], {t: k for k, t in enumerate(sorted(set(d["texts"])))}
said = [text[t] for t in d["texts"]]
part = torch.tensor([1.0] * 32 + [1.5] * 32 + [1.35] * 32 + [1.35] * 32)
part = part / part.mean()
mean = torch.cat(Y).mean(0)
E, C = {}, {}
for tag, f in files.items():
    W = json.load(open(f))
    W = W.get("train", W)
    rows, names = [], {}
    for i, n in enumerate(d["names"]):
        for g, a, b in W[n]:
            if (b - a) * len(Y[i]) >= 0.25:
                rows.append((i, names.setdefault(g, len(names)), a * len(Y[i]), b * len(Y[i])))
    use = torch.stack([read_phases(Y[i], torch.tensor([a]), torch.tensor([b]), P)[0] for i, _, a, b in rows])
    g, s = torch.tensor([r[1] for r in rows]), torch.tensor([said[r[0]] for r in rows])
    total, n = torch.zeros(len(names), P, 128).index_add_(0, g, use), torch.bincount(g, minlength=len(names)).float()
    key, back = torch.unique(g * len(text) + s, return_inverse=True)  # uses of one name in one sentence are left out together
    mine, k = torch.zeros(len(key), P, 128).index_add_(0, back, use), torch.bincount(back).float()
    left = n[g] - k[back]
    form = (total[g] - mine[back] + mean) / (left + 1)[:, None, None]  # drawn to the mean motion as if it had been one more use
    e, base, has = [], [], []
    at = {}
    for r, (i, _, a, b) in enumerate(rows):
        at.setdefault(i, []).append((r, a, b))
    for i, y in enumerate(Y):
        x, m = mean.expand(len(y), -1).clone(), torch.zeros(len(y), dtype=torch.bool)
        for r, a, b in at.get(i, []):
            t = torch.arange(len(y)) + 0.5
            w = (t >= a) & (t < b)
            q = ((t[w] - a) / (b - a) * P - 0.5).clamp(0, P - 1)
            lo = q.floor().long().clamp(max=P - 2)
            x[w], m[w] = form[r][lo] + (q - lo)[:, None] * (form[r][lo + 1] - form[r][lo]), True
        e.append(((x - y).square() * part).mean(-1)), base.append(((mean - y).square() * part).mean(-1)), has.append(m)
    E[tag], C[tag], base = torch.cat(e), torch.cat(has), torch.cat(base)
    print(f"{c} {tag:14s} {len(names)} names, {len(rows)} uses, median uses of a name's sentence-mates {left.median():.0f}, covers {100 * C[tag].float().mean():.1f} % of the tokens | explained inside its windows {100 * (1 - E[tag][C[tag]].mean() / base[C[tag]].mean()):.2f} %", flush=True)
both = torch.stack(list(C.values())).all(0)
print(f"   same tokens for all ({100 * both.float().mean():.1f} %): " + ", ".join(f"{k} {100 * (1 - v[both].mean() / base[both].mean()):.2f} %" for k, v in E.items()) + f"; mean motion {base[both].mean():.3f}")
