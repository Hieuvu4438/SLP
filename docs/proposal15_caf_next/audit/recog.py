"""Context-limited pose-to-gloss reader used only to audit content, never to train a generator.

Trained with CTC on ground-truth TRAIN clips. Every sentence generated in `*_train300` is removed
from its training set, and model selection uses another sentence-disjoint slice of TRAIN.
The receptive field is about 1.3 s so the score reflects the sign, not the sentence.
"""

import json
import sys

import numpy as np
import torch
from common import OUT, load, split
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state


@torch.no_grad()
def features(fk, x):
    t = torch.as_tensor(np.asarray(x)).float().to(next(fk.buffers()).device)[None]
    j, lh, rh = fk.forward_soke(t)
    s = extract_chereme_state(j, lh, rh)
    n = t.shape[1]
    tips = torch.stack((s["lhand_c"], s["rhand_c"]), 2)[0][:, :, [4, 6, 8, 10, 12, 14, 16, 18, 20]]
    f = torch.cat(
        [
            s["landmarks"][0, :, [2, 3, 6]].reshape(n, 9) / 0.12,
            s["landmarks"][0, :, :2].reshape(n, 6) / 0.12,
            s["palm_rot"][0][..., :2].reshape(n, 12) / 0.6,
            tips.reshape(n, 54) / 0.03,
        ],
        1,
    )
    return f.half().cpu()


def batched(fk, seqs, size=48):
    """FK works frame by frame, so clips are concatenated (same values, about 18x faster)."""
    out = []
    for s in range(0, len(seqs), size):
        part = seqs[s : s + size]
        out += list(features(fk, np.concatenate(part)).split([len(x) for x in part]))
    return out


DEV = "cuda" if torch.cuda.is_available() else "cpu"
SLICES = dict(place=slice(0, 15), rot=slice(15, 27), shape=slice(27, 81))


class Reader(nn.Module):
    """TCN, total stride 4, receptive field 33 frames."""

    def __init__(self, d, k, w=384):
        super().__init__()
        self.inp = nn.Linear(2 * d, w)
        self.a = nn.ModuleList([nn.Conv1d(w, w, 3, padding=1) for _ in range(5)])
        self.n = nn.ModuleList([nn.BatchNorm1d(w) for _ in range(5)])
        self.out = nn.Linear(w, k)

    def forward(self, x, valid):
        dx = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
        h = F.dropout(self.inp(torch.cat((x, 3 * dx), -1)), 0.1, self.training).transpose(1, 2)
        m = valid[:, None].float()
        for i, (c, n) in enumerate(zip(self.a, self.n)):
            h = (h + F.gelu(n(c(h * m)))) * m
            h = F.dropout(h, 0.25, self.training)
            if i in (1, 3):
                h = F.avg_pool1d(h, 2, ceil_mode=True)
                m = F.max_pool1d(m, 2, ceil_mode=True)
        return self.out(h.transpose(1, 2)).float().log_softmax(-1), m[:, 0].sum(1).long()


def collate(fs, aug=None):
    xs = []
    for f in fs:
        x = f.float()
        if aug is not None:
            n = max(16, round(len(x) * aug.uniform(0.8, 1.25)))
            x = F.interpolate(x.T[None], size=n, mode="linear", align_corners=True)[0].T
            if aug.random() < 0.4:  # generated motion is smoother than fitted motion
                x = F.avg_pool1d(F.pad(x.T[None], (2, 2), "replicate"), 5, 1)[0].T
            x = x + 0.08 * torch.randn_like(x)
            for s in SLICES.values():
                if aug.random() < 0.08:
                    x[:, s] = 0
        xs.append(x)
    v = torch.nn.utils.rnn.pad_sequence([torch.ones(len(x), dtype=torch.bool) for x in xs], batch_first=True)
    return pad_sequence(xs, batch_first=True).to(DEV), v.to(DEV)


def greedy(lp, n):
    out = []
    for r, k in zip(lp.argmax(-1).cpu().numpy(), n.tolist()):
        r = r[:k]
        out.append([int(a) for a, b in zip(r, np.r_[-1, r[:-1]]) if a != b and a != 0])
    return out


def align(h, r):
    """Edit distance plus the set of reference positions matched exactly."""
    d = np.zeros((len(h) + 1, len(r) + 1), int)
    d[:, 0], d[0] = np.arange(len(h) + 1), np.arange(len(r) + 1)
    for i in range(1, len(h) + 1):
        for j in range(1, len(r) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (h[i - 1] != r[j - 1]))
    i, j, hit = len(h), len(r), []
    while i and j:
        if h[i - 1] == r[j - 1] and d[i, j] == d[i - 1, j - 1]:
            hit.append(j - 1)
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return d[-1, -1], hit


@torch.no_grad()
def decode(net, fs):
    net.eval()
    out = []
    for s in range(0, len(fs), 32):
        x, v = collate(fs[s : s + 32])
        lp, n = net(x, v)
        out += greedy(lp, n)
    return out


def rates(hyp, ref, freq=None):
    err = [align(h, r) for h, r in zip(hyp, ref)]
    n = sum(map(len, ref))
    res = dict(wer=100 * sum(e for e, _ in err) / n, recall=100 * sum(len(h) for _, h in err) / n, len_ratio=sum(map(len, hyp)) / n)
    if freq is not None:
        for lo, hi in ((0, 20), (20, 60), (60, 300), (300, 10**9)):
            a = [(k in set(h)) for (_, h), r in zip(err, ref) for k, g in enumerate(r) if lo <= freq.get(g, 0) < hi]
            if a:
                res[f"recall_f{lo}"] = 100 * float(np.mean(a))
                res[f"n_f{lo}"] = len(a)
    return res


def main(c):
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    fk = KinemaSMPLX().cuda().eval()
    tr, va = split(c, "train"), split(c)
    cache = OUT / f"{c}_reader_feats.pt"
    if cache.exists():
        ft = torch.load(cache)
    else:
        ft = batched(fk, [tr.targets[i] for i in range(len(tr.inputs))])
        torch.save(ft, cache)
    print("features", len(ft), flush=True)
    vocab = ["<blank>"] + sorted({g for x in tr.inputs for g in x["gloss"].split()})
    ix = {g: i for i, g in enumerate(vocab)}
    lab = [[ix[g] for g in x["gloss"].split()] for x in tr.inputs]
    t300 = load(f"{c}_train300")
    ban = {tr.inputs[i]["text"] for i in t300}
    texts = sorted({x["text"] for x in tr.inputs} - ban)
    hold = set(np.array(texts, dtype=object)[rng.permutation(len(texts))[: len(texts) // 20]])
    fit = [i for i, x in enumerate(tr.inputs) if x["text"] not in ban and x["text"] not in hold and len(lab[i])]
    dev = [i for i, x in enumerate(tr.inputs) if x["text"] in hold]
    net = Reader(81, len(vocab)).cuda()
    epochs, bs = 40, 32
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(fit) // bs), pct_start=0.15)
    best = (1e9, None)
    size = np.array([len(ft[i]) for i in fit])
    for ep in range(epochs):
        net.train()
        order = np.argsort(size + rng.uniform(-15, 15, len(size)))
        batches = [order[s : s + bs] for s in range(0, len(order) - bs + 1, bs)]
        for b in [batches[k] for k in rng.permutation(len(batches))]:
            ids = [fit[k] for k in b]
            x, v = collate([ft[i] for i in ids], rng)
            lp, n = net(x, v)
            y = [torch.tensor(lab[i]) for i in ids]
            loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(y).cuda(), n.cpu(), torch.tensor([len(k) for k in y]), zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
        if ep % 4 == 3 or ep == epochs - 1:
            r = rates(decode(net, [ft[i] for i in dev]), [lab[i] for i in dev])
            print(ep, round(loss.item(), 3), {k: round(q, 2) for k, q in r.items()}, flush=True)
            if r["wer"] < best[0]:
                best = (r["wer"], {k: q.detach().cpu().clone() for k, q in net.state_dict().items()})
    net.load_state_dict(best[1])
    torch.save(dict(state=best[1], vocab=vocab), OUT / f"{c}_reader.pt")
    evaluate(c, net, vocab, fk, tr, va, ft)


def evaluate(c, net, vocab, fk, tr, va, ft):
    ix = {g: i for i, g in enumerate(vocab)}
    freq = {}
    for x in tr.inputs:
        for g in x["gloss"].split():
            freq[ix[g]] = freq.get(ix[g], 0) + 1
    free, t300 = load(f"{c}_free"), load(f"{c}_train300")
    res = {}

    def run(tag, seqs, items, cached=None):
        ref = [[ix.get(g, -1) for g in x["gloss"].split()] for x in items]
        hyp = decode(net, cached if cached is not None else batched(fk, seqs))
        res[tag] = rates(hyp, ref, freq)
        print(tag, len(ref), {k: round(v, 2) for k, v in res[tag].items()}, flush=True)
        return hyp

    n = len(va.inputs)
    run("val_gt", [va.targets[i] for i in range(n)], va.inputs)
    run("val_v23", [free[i] for i in range(n)], va.inputs)
    sub = list(load(f"{c}_draw0"))
    items = [va.inputs[i] for i in sub]
    run("sub_gt", [va.targets[i] for i in sub], items)
    for tag, name in (("codec", "codec"), ("v23", "draw0"), ("v23_oracleT", "oracle"), ("one_step", "ode1"), ("stage2", "s2draw0"), ("swapped_text", "swap")):
        p = load(f"{c}_{name}")
        run("sub_" + tag, [p[i] for i in sub], items)
    t = list(t300)
    run("train_gt", None, [tr.inputs[i] for i in t], [ft[i] for i in t])
    run("train_v23", [t300[i] for i in t], [tr.inputs[i] for i in t])
    s2 = load(f"{c}_s2train300")
    run("train_stage2", [s2[i] for i in t], [tr.inputs[i] for i in t])
    (OUT / f"{c}_reader.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
