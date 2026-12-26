"""Learned sign-form codes against word names: which label, guessed from the sentence, leads to the right movement? (CPU, train clips only)

Sign windows come from the gloss-free plans. 80 % of the sentences fit the codes (k-means on the movement) and a small network
sentence + place -> label; the other 20 % are the test. The guessed label is shown as the mean movement of its uses.
  dist   distance of the shown movement to the real one, 1 = always showing the mean movement (rewards averages)
  found  shown movement is nearer to its real sign than to 19 real signs of other sentences, chance 5 % (does not reward averages)
usage: codes.py <corpus> [K ...]
"""

import json
import sys
from collections import Counter

import numpy as np
import torch
from kit import split
from torch import nn

c, Ks = sys.argv[1], [int(k) for k in sys.argv[2:]] or [256, 1024, 2048]
torch.set_num_threads(8)
torch.manual_seed(0)
PH = 6
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plan, text = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"], {x["name"]: x["text"] for x in split(c, "train").inputs}
rows, name, clip, place = [], [], [], []
for i, (n, y) in enumerate(zip(cache["names"], cache["y"])):
    for g, a, e in plan[n]:
        u = round(a * len(y))
        v = max(u + 1, round(e * len(y)))
        if u < len(y):
            rows.append(nn.functional.interpolate(y[u:v].float().T[None], size=PH, mode="linear", align_corners=False)[0].T.flatten())
            name.append(g), clip.append(i), place.append((a + e) / 2)
X, clip, place = torch.stack(rows), torch.tensor(clip), torch.tensor(place)
says = [text[n] for n in cache["names"]]
sent = {t: k for k, t in enumerate(sorted(set(says)))}
sid = torch.tensor([sent[t] for t in says])
test = (torch.rand(len(sent), generator=torch.Generator().manual_seed(0)) < 0.2)[sid[clip]]
fit = ~test
X = (X - X[fit].mean(0)) / X[fit].std(0).clamp_min(1e-4)
V = torch.linalg.eigh(X[fit].T @ X[fit] / fit.sum())[1][:, -96:]
Z = X @ V


def words(t):
    if c == "csl":
        t = "".join(q for q in t if q.isalnum())
        return list(t) + [t[k : k + 2] for k in range(len(t) - 1)]
    return t.lower().split()


count = Counter(w for t in {says[int(i)] for i in clip[fit]} for w in set(words(t)))
vocab = {w: k + 1 for k, w in enumerate(w for w, n in count.items() if n >= 2)}
bags = [[vocab[w] for w in words(t) if w in vocab] or [0] for t in says]
L = max(map(len, bags))
W = torch.tensor([b + [0] * (L - len(b)) for b in bags])
P = torch.stack([(torch.arange(L) + 0.5) / len(b) for b in bags])


class Guess(nn.Module):
    """a place in the clip looks at the words of the sentence and at where they stand"""

    def __init__(self, n, d=256):
        super().__init__()
        self.e, self.p, self.q = nn.Embedding(len(vocab) + 1, d, padding_idx=0), nn.Linear(17, d), nn.Linear(17, d)
        self.a, self.b = (nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True) for _ in range(2))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.3), nn.Linear(2 * d, n))

    def wave(self, t):
        k = torch.arange(8) * torch.pi
        return torch.cat((t[..., None], (t[..., None] * k).sin(), (t[..., None] * k).cos()), -1)

    def forward(self, w, p, t):
        pad = (w == 0) & (torch.arange(w.shape[1]) > 0)
        h = nn.functional.dropout(self.e(w), 0.2, self.training) + self.p(self.wave(p))
        h = h + self.a(self.n1(h), self.n1(h), self.n1(h), key_padding_mask=pad)[0]
        q = self.q(self.wave(t))[:, None]
        return self.o((q + self.b(q, self.n2(h), self.n2(h), key_padding_mask=pad)[0])[:, 0])


def guess(y, n, epochs=8):
    net, ids = Guess(n), fit.nonzero()[:, 0]
    steps = epochs * (len(ids) // 256)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps + 1)
    for s in range(steps):
        k = ids[torch.randint(len(ids), (256,))]
        loss = nn.functional.cross_entropy(net(W[clip[k]], P[clip[k]], place[k]), y[k], label_smoothing=0.1)
        opt.zero_grad(), loss.backward(), opt.step(), lr.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(W[clip[k]], P[clip[k]], place[k]).softmax(-1) for k in test.nonzero()[:, 0].split(1024)])


def kmeans(z, k, it=25):
    m = z[torch.randperm(len(z))[:k]].clone()
    for _ in range(it):
        a = torch.cat([torch.cdist(q, m).argmin(1) for q in z.split(8192)])
        n = torch.bincount(a, minlength=k)
        m = torch.where(n[:, None] > 0, torch.zeros_like(m).index_add_(0, a, z) / n.clamp_min(1)[:, None], z[torch.randint(len(z), (k,))])
    return m


T, own = Z[test], sid[clip[test]]
r = torch.Generator().manual_seed(1)
others = torch.randint(len(T), (len(T), 19), generator=r)
for _ in range(20):
    bad = own[others] == own[:, None]
    others[bad] = torch.randint(len(T), (int(bad.sum()),), generator=r)
base = (T - Z[fit].mean(0)).square().sum(1).mean()
keep = {}


def show(label, x):
    d, e = (x - T).square().sum(1), (x[:, None] - T[others]).square().sum(-1).min(1).values
    ok = (d < e).float()
    keep[label] = (d, ok)
    line = f"{c} {label:34s} dist {(d.mean() / base).item():.3f}  found {100 * ok.mean():.1f} %"
    ref = "word name, guessed" if "guessed" in label else "word name, true label"
    if ref in keep and ref != label:
        diff = ok - keep[ref][1]
        n = len(sent)
        s, m = torch.zeros(n).index_add_(0, own, diff), torch.bincount(own, minlength=n).float()
        s, m = s[m > 0], m[m > 0]
        boot = torch.stack([s[k].sum() / m[k].sum() for k in torch.randint(len(s), (1000, len(s)), generator=r)])
        line += f"  against names {100 * diff.mean():+.1f} [{100 * boot.quantile(0.025):+.1f}, {100 * boot.quantile(0.975):+.1f}]"
    print(line, flush=True)


print(f"{c}: {int(fit.sum())} signs to fit, {int(test.sum())} to test, {len(sent)} sentences", flush=True)
n = Counter(g for g, f in zip(name, fit.tolist()) if f)
known = {g: k + 1 for k, g in enumerate(g for g, m in n.items() if m >= 5)}
labels = {"word name": (torch.tensor([known.get(g, 0) for g in name]), len(known) + 1)}
for k in Ks:
    m = kmeans(Z[fit], k)
    labels[f"code {k}"] = (torch.cat([torch.cdist(q, m).argmin(1) for q in Z.split(8192)]), k)
for tag, (y, k) in labels.items():
    n = torch.bincount(y[fit], minlength=k)
    m = torch.zeros(k, Z.shape[1]).index_add_(0, y[fit], Z[fit]) / n.clamp_min(1)[:, None]
    show(f"{tag}, true label", m[y[test]])
    p = guess(y, k)
    print(f"{c} {tag}: {k} labels, guessed right {100 * (p.argmax(-1) == y[test]).float().mean():.1f} %", flush=True)
    show(f"{tag}, guessed, likeliest", m[p.argmax(-1)]) if tag != "word name" else show("word name, guessed", m[p.argmax(-1)])
    show(f"{tag}, guessed, average", p @ m)
