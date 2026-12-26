"""Can a small network write the usual form of a sign from its name as well as a table of means? (CPU, training clips only)

5 % of the training sentences are kept apart. Table: mean of the uses in the other clips (at least 5 clips, else the mean motion).
Network: word pieces of the name (+ a vector of its own) -> phases x latent, least squares on the same uses.
usage: written_forms.py <corpus> [steps] [z [tag=tilex]]    -> share of the variance of the uses kept apart that the form explains, by number of training clips
z: also with the cross-fitted evidence of every use (how surely the word is signed there): a table weighted by max(z,0)^2 against
a network that is told z; explained variance by z"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from methods.articulator_flow.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from methods.articulator_flow.plans import RARE, SignBook
from methods.articulator_flow.prototypes import read_phases

c, steps, P = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000, 6
torch.manual_seed(0)
tr = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plans = json.loads(Path(f"outputs/caf_improve/plans/{c}.json").read_text())["train"]
plans = [plans[n] for n in tr["names"]]
said = sorted(set(tr["texts"]))
apart = set(np.random.default_rng(0).permutation(said)[: len(said) // 20].tolist())
out = np.array([t in apart for t in tr["texts"]])
tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
book = SignBook.of([[g for g, *_ in q] for q, o in zip(plans, out) if not o], tok, 5)
clips = Counter(g for q, o in zip(plans, out) if not o for g in {g for g, *_ in q})
store = torch.load(Path(DEFAULT_QWEN_PATH) / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
words = store[next(k for k in store if k.endswith("embed_tokens.weight"))].detach().float()

with_z = "z" in sys.argv[3:]
tag = next((a[4:] for a in sys.argv[3:] if a.startswith("tag=")), "tilex")  # which file of evidence
Z = json.loads(Path(f"outputs/caf_improve/plans/{c}_{tag}_evidence.json").read_text()) if with_z else {}
sign, name, use, test, sure = [], [], [], [], []
for y, q, o, clip in zip(tr["y"], plans, out, tr["names"], strict=True):
    if not q:
        continue
    B = book.batch([[g for g, *_ in q]], [np.array([z[1:] for z in q]).reshape(-1, 2)])
    s, k = B["sign"][0, 1:-1], B["cut"][0, 1:-1] * len(y)
    keep = k[:, 1] - k[:, 0] >= 0.25
    sign.append(s[keep]), use.append(read_phases(y.float(), k[keep, 0], k[keep, 1], P)), test.append(torch.full((int(keep.sum()),), bool(o)))
    name += [g for (g, *_), v in zip(q, keep.tolist(), strict=True) if v]
    if with_z:
        sure.append(torch.tensor(Z.get(clip) or [float("nan")] * len(q))[keep])
sign, use, test = torch.cat(sign), torch.cat(use), torch.cat(test)
all_names = sorted(set(name))
at = {g: i for i, g in enumerate(all_names)}
ids = torch.tensor([at[g] for g in name])
piece = torch.stack([words[torch.tensor(book.pieces(g) or [0])].mean(0) for g in all_names])
seen = torch.tensor([clips[g] for g in all_names])[ids]
print(f"{c}: {len(use)} uses of {len(all_names)} names, {int(test.sum())} kept apart; {len(book) - 3} entries; pieces std {piece.std():.3f}", flush=True)

mean = use[~test].mean(0)
n = torch.bincount(sign[~test], minlength=len(book)).float()
n[RARE] = 0
table = torch.zeros(len(book), P, 128).index_add_(0, sign[~test], use[~test] * (sign[~test] != RARE)[:, None, None]) / (n + 1)[:, None, None]


class Form(nn.Module):
    def __init__(self, own, width=1024, told=False):
        super().__init__()
        self.own = nn.Embedding(len(book), 1024) if own else None
        if own:
            nn.init.zeros_(self.own.weight)
        self.net = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width), nn.SiLU(), nn.Linear(width, P * 128))
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        self.told = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, 1024)) if told else None
        if told:
            nn.init.zeros_(self.told[-1].weight), nn.init.zeros_(self.told[-1].bias)

    def forward(self, i, s, z=None):
        x = piece[i] + (self.own(s) if self.own is not None else 0)
        if self.told is not None:
            known = (~z.isnan()).float()
            z = z.nan_to_num().clamp(-3, 5) / 3
            x = x + self.told(torch.stack([z, z.square(), known], -1))
        return self.net(x).unflatten(-1, (P, 128))


bins = [(0, 0), (1, 4), (5, 19), (20, 99), (100, 10**9)]


def report(tag, guess):
    e, b = (guess - use[test]).square().mean((1, 2)), (mean - use[test]).square().mean((1, 2))
    k = seen[test]
    row = {f"{u}-{v}" if v < 10**9 else f"{u}+": f"{100 * (1 - e[(k >= u) & (k <= v)].sum() / b[(k >= u) & (k <= v)].sum()):.1f}" for u, v in bins if ((k >= u) & (k <= v)).any()}
    print(f"   {tag:34s} error {e.mean():.4f}  explained {100 * (1 - e.mean() / b.mean()):.2f} %  by clips {row}", flush=True)
    return float(e.mean())


if with_z:
    sure = torch.cat(sure)
    ok = ~sure.isnan()
    print(f"   evidence known for {100 * ok.float().mean():.1f} % of the uses; z < 1: {100 * (sure[ok] < 1).float().mean():.0f} %", flush=True)
    levels = [(-99, 0), (0, 1), (1, 2), (2, 3), (3, 99)]

    def by_z(tag, guess):
        e, b, k = (guess - use[test]).square().mean((1, 2)), (mean - use[test]).square().mean((1, 2)), sure[test]
        row = {f"{u}..{v}": f"{100 * (1 - e[(k >= u) & (k < v)].sum() / b[(k >= u) & (k < v)].sum()):.1f}" for u, v in levels}
        print(f"   {tag:44s} explained {100 * (1 - e[~k.isnan()].sum() / b[~k.isnan()].sum()):.2f} %  by z {row}", flush=True)

    print("   uses kept apart by z:", {f"{u}..{v}": int(((sure[test] >= u) & (sure[test] < v)).sum()) for u, v in levels})
    w = torch.where(ok, sure.clamp_min(0) ** 2 + 1e-3, 0)
    w = (w * (sign != RARE))[~test]
    even = torch.bincount(sign[~test], minlength=len(book)).float()
    w = w * (even / torch.zeros(len(book)).index_add_(0, sign[~test], w).clamp_min(1e-9))[sign[~test]]
    heavy = torch.zeros(len(book), P, 128).index_add_(0, sign[~test], use[~test] * w[:, None, None]) / (n + 1)[:, None, None]
    by_z("table of means", table[sign[test]])
    by_z("table weighted by max(z,0)^2", heavy[sign[test]])
    i_tr, rng = ((~test) & ok).nonzero()[:, 0], torch.Generator().manual_seed(0)
    for told in (False, True):
        g = Form(True, told=told)
        opt = torch.optim.AdamW(g.parameters(), lr=3e-4, weight_decay=0.03, betas=(0.9, 0.95))
        for k in range(steps):
            for q in opt.param_groups:
                q["lr"] = 3e-4 * min(1, (k + 1) / 150) * (0.1 + 0.45 * (1 + np.cos(np.pi * k / steps)))
            b = i_tr[torch.randint(len(i_tr), (300,), generator=rng)]
            hide = torch.rand(len(b), generator=rng) < 0.1
            loss = (g(ids[b], sign[b], sure[b].masked_fill(hide, float("nan"))) - use[b]).square().mean()
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            if not told:
                by_z("network, not told", g(ids[test], sign[test], sure[test]))
                continue
            by_z("network told z", g(ids[test], sign[test], sure[test]))
            by_z("network told nothing", g(ids[test], sign[test], torch.full_like(sure[test], float("nan"))))
            for ask in (0.0, 1.0, 2.0, 3.0):
                f = g(ids[test], sign[test], torch.full_like(sure[test], ask))
                by_z(f"network asked for z = {ask:.0f}", f)
                print(f"      size of the form (rms around the mean motion) {float((f - mean).square().mean().sqrt()):.3f}; the weighted table {float((heavy[sign[test]] - mean).square().mean().sqrt()):.3f}, the even table {float((table[sign[test]] - mean).square().mean().sqrt()):.3f}, real uses {float((use[test] - mean).square().mean().sqrt()):.3f}", flush=True)
    raise SystemExit

print("   uses kept apart by clips:", {f"{u}-{v}" if v < 10**9 else f"{u}+": int(((seen[test] >= u) & (seen[test] <= v)).sum()) for u, v in bins})
T = report("table of means", table[sign[test]])
i_tr, rng = (~test).nonzero()[:, 0], torch.Generator().manual_seed(0)
for own in (True, False):
    g = Form(own)
    opt = torch.optim.AdamW(g.parameters(), lr=3e-4, weight_decay=0.03, betas=(0.9, 0.95))
    for k in range(steps):
        for q in opt.param_groups:
            q["lr"] = 3e-4 * min(1, (k + 1) / 150) * (0.1 + 0.45 * (1 + np.cos(np.pi * k / steps)))
        b = i_tr[torch.randint(len(i_tr), (300,), generator=rng)]
        loss = (g(ids[b], sign[b]) - use[b]).square().mean()
        opt.zero_grad(), loss.backward(), opt.step()
        if k + 1 in (300, 1000, steps):
            with torch.no_grad():
                r = report(f"network{' + own vector' if own else ', pieces only'}, step {k + 1}", g(ids[test], sign[test]))
    print(f"   -> {r / T:.4f} x the error of the table", flush=True)
