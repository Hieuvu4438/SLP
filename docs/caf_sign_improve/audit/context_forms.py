"""Does the way a sign is made depend on the signs next to it, and can that be learned? (CPU, training clips only)

Speech synthesis went from phones to phones in context. Here the form of a sign (six phases of the codec's latent) is written by
least squares from its name and evidence alone, and from more: the length of its window, the names of both neighbours, the whole plan
through a small transformer. 5 % of the training sentences are kept apart; the numbers are shares of the variance of their uses.
usage: context_forms.py <corpus> [steps=3000] [tag=winx] [width=512] [drop=0.1] [only=<model>+...]
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods.articulator_flow.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from methods.articulator_flow.model import clarity
from methods.articulator_flow.plans import SignBook
from methods.articulator_flow.prototypes import read_phases

c = sys.argv[1]
k = dict(a.split("=") for a in sys.argv[2:])
steps, width, drop, P = int(k.get("steps", 3000)), int(k.get("width", 512)), float(k.get("drop", 0.1)), 6
torch.manual_seed(0)
torch.backends.mha.set_fastpath_enabled(False)  # gives nan for a float mask in eval mode
tr = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plans = json.loads(Path(f"outputs/caf_improve/plans/{c}.json").read_text())["train"]
Z = json.loads(Path(f"outputs/caf_improve/plans/{c}_{k.get('tag', 'winx')}_evidence.json").read_text())
said = sorted(set(tr["texts"]))
apart = set(np.random.default_rng(0).permutation(said)[: len(said) // 20].tolist())
tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
rows = [(y.float(), plans[n], t in apart, Z.get(n)) for y, n, t in zip(tr["y"], tr["names"], tr["texts"], strict=True) if plans[n]]
book = SignBook.of([[g for g, *_ in q] for _, q, o, _ in rows if not o], tok, 5)
clips = Counter(g for _, q, o, _ in rows if not o for g in {g for g, *_ in q})
store = torch.load(Path(DEFAULT_QWEN_PATH) / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
words = store[next(n for n in store if n.endswith("embed_tokens.weight"))].detach().float()
names = ["", *sorted({g for _, q, _, _ in rows for g, *_ in q})]
at = {g: i for i, g in enumerate(names)}
piece = torch.stack([torch.zeros(1024)] + [words[torch.tensor(book.pieces(g) or [0])].mean(0) for g in names[1:]])
L = max(len(q) for _, q, _, _ in rows) + 2
N = len(rows)
name, sign, sure = torch.zeros(N, L, dtype=torch.long), torch.zeros(N, L, dtype=torch.long), torch.full((N, L), float("nan"))
cut, use, there, good = torch.zeros(N, L, 2), torch.zeros(N, L, P, 128), torch.zeros(N, L, dtype=torch.bool), torch.zeros(N, L, dtype=torch.bool)
for i, (y, q, _, z) in enumerate(rows):
    B, n = book.batch([[g for g, *_ in q]], [np.array([v[1:] for v in q]).reshape(-1, 2)]), len(q) + 2
    sign[i, :n], cut[i, :n], there[i, :n] = B["sign"][0], B["cut"][0] * len(y), True
    name[i, 1 : n - 1] = torch.tensor([at[g] for g, *_ in q])
    if z:
        sure[i, 1 : n - 1] = torch.tensor(z)
    w = cut[i, :n, 1] - cut[i, :n, 0] >= 0.25
    use[i, :n][w] = read_phases(y, cut[i, :n][w, 0], cut[i, :n][w, 1], P)
    good[i, 1 : n - 1] = w[1:-1]  # judged: the signs, not the rest before and after
long = (cut[..., 1] - cut[..., 0]).clamp_min(0.25).log()
total = torch.tensor([len(y) for y, *_ in rows]).float()[:, None]
place = torch.stack([long - 1.0, (long - total.log() + 2.0), cut[..., 0] / total, cut[..., 1] / total], -1)
out = torch.tensor([o for _, _, o, _ in rows])
seen = torch.tensor([0] + [clips[g] for g in names[1:]])[name]
print(f"{c}: {int(good.sum())} uses, {int(good[out].sum())} of them in {int(out.sum())} clips kept apart", flush=True)
mean = use[~out][good[~out]].mean(0)


class Writer(nn.Module):
    def __init__(self, length: bool, near: int, layers: int):
        """near: neighbours on both sides that a feed-forward writer sees; layers > 0: a transformer over the plan"""
        super().__init__()
        self.length, self.near = length, near
        self.own = nn.Embedding(len(book), 1024)
        nn.init.zeros_(self.own.weight)
        self.enter = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        self.told = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, width))
        self.place = nn.Sequential(nn.Linear(4, 128), nn.SiLU(), nn.Linear(128, width)) if length else None
        self.mix = nn.ModuleList(nn.TransformerEncoderLayer(width, 8, 4 * width, drop, F.gelu, batch_first=True, norm_first=True) for _ in range(layers))
        self.where = nn.Parameter(torch.randn(41, 8) * 0.02) if layers else None  # bias of attention by distance
        self.leave = nn.Sequential(nn.LayerNorm(width * (2 * near + 1)), nn.Dropout(drop), nn.Linear(width * (2 * near + 1), 1024), nn.SiLU(), nn.Linear(1024, P * 128))
        nn.init.zeros_(self.leave[-1].weight), nn.init.zeros_(self.leave[-1].bias)

    def forward(self, i, hide=None):
        z = sure[i] if hide is None else sure[i].masked_fill(hide[:, None], float("nan"))
        x = self.enter(piece[name[i]] + self.own(sign[i])) + self.told(clarity(z)) + (self.place(place[i]) if self.length else 0)
        x = x * there[i][..., None]
        if len(self.mix):
            n = x.shape[1]
            d = (torch.arange(n)[None] - torch.arange(n)[:, None]).clamp(-20, 20) + 20
            bias = self.where[d].permute(2, 0, 1)[None].expand(len(i), -1, -1, -1).masked_fill(~there[i][:, None, None], -1e9).reshape(-1, n, n)
            for f in self.mix:
                x = f(x, src_mask=bias)
        if self.near:
            x = torch.cat([F.pad(x, (0, 0, self.near, self.near))[:, u : u + x.shape[1]] for u in range(2 * self.near + 1)], -1)
        return self.leave(x).unflatten(-1, (P, 128))


def explained(g):
    g.eval()
    e = b = 0
    bins = [(0, 4), (5, 29), (30, 99), (100, 10**9)]
    part = np.zeros((len(bins), 2))
    with torch.no_grad():
        for i in torch.split(out.nonzero()[:, 0], 256):
            w = good[i]
            u, v = (g(i)[w] - use[i][w]).square().mean((1, 2)), (mean - use[i][w]).square().mean((1, 2))
            e, b = e + float(u.sum()), b + float(v.sum())
            for q, (lo, hi) in enumerate(bins):
                s = (seen[i][w] >= lo) & (seen[i][w] <= hi)
                part[q] += float(u[s].sum()), float(v[s].sum())
    g.train()
    return 100 * (1 - e / b), "  ".join(f"{lo}{'+' if hi > 10**8 else f'-{hi}'}: {100 * (1 - a / z):.1f}" for (lo, hi), (a, z) in zip(bins, part) if z)


train = (~out).nonzero()[:, 0]
kinds = {"name": (False, 0, 0), "name and length": (True, 0, 0), "one neighbour each side": (True, 1, 0), "two neighbours each side": (True, 2, 0), "transformer": (True, 0, 2)}
for tag, kind in kinds.items():
    if tag not in k.get("only", tag).split("+"):
        continue
    torch.manual_seed(0)
    g, rng, t0 = Writer(*kind), torch.Generator().manual_seed(0), time.time()
    opt = torch.optim.AdamW(g.parameters(), lr=3e-4, weight_decay=0.03, betas=(0.9, 0.95))
    log = []
    for s in range(steps):
        for q in opt.param_groups:
            q["lr"] = 3e-4 * min(1, (s + 1) / 150) * (0.1 + 0.45 * (1 + np.cos(np.pi * s / steps)))
        i = train[torch.randint(len(train), (48,), generator=rng)]
        w = good[i]
        loss = (g(i, torch.rand(len(i), generator=rng) < 0.1)[w] - use[i][w]).square().mean()
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
        opt.step()
        if (s + 1) % (steps // 5) == 0:
            log.append(f"{explained(g)[0]:.2f}")
    v, by = explained(g)
    print(f"   {tag:28s} explained {v:.2f} %  (while learning {' '.join(log)}; training loss {loss.item():.3f})  by training clips  {by}   {time.time() - t0:.0f} s", flush=True)
