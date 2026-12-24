"""PHOENIX: does the produced movement still identify the intended sign? (CPU)

A gloss classifier is trained on ground-truth TRAIN segments only (RWTH forced alignment of the
real video). It reads one segment: both wrists relative to the neck, palm frame, fingertips in
the palm frame, 12 time samples. It is evaluated on validation truth, codec round trip, V23,
Stage-2 and one-step V23. Predicted segments are found by the body DTW path to the reference and,
more generously, by the best-scoring window within 15 % of the clip around that place.
"""

import collections
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import OUT, load, split
from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments, gloss_segments
from joblib import Parallel, delayed
from probes import KinemaSMPLX, _fast_dtw_path, cost, state

ARCHIVE = Path("outputs/morae_slp/lexical_bridge/phoenix/rwth_multistream.tar.gz")
RAW = Path("data/raw/soke/Phoenix_2014T")
STEPS = 12
FK = None
PART = dict(place=slice(0, 6), rot=slice(6, 18), shape=slice(18, 48))


def track(x, valid=None):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    with torch.no_grad():
        b, h, c, r, v, _ = state(FK, x)
    w = b[:, 5:7] - b[:, :1]
    f = np.concatenate([w.reshape(len(x), 6) / 0.12, r[..., :2].reshape(len(x), 12) / 0.6, c[:, :, 4::4].reshape(len(x), 30) / 0.03], 1)
    return b, f.astype(np.float32)


def tracks(seqs):
    parts = np.array_split(np.arange(len(seqs)), min(80, len(seqs)))

    def work(ix):
        return [track(seqs[k]) for k in ix]

    return [t for r in Parallel(n_jobs=8)(delayed(work)(p) for p in parts) for t in r]


def spans(sp, name, labels, frames):
    """Gloss windows on the cropped pose timeline."""
    out = {}
    for i, x in enumerate(sp.inputs):
        fr = sorted(frames.get(x["name"], []))
        files = sorted((RAW / x["name"]).glob("images*.pkl"))
        if not fr or not files or any(k != j for j, (k, _) in enumerate(fr, 1)):
            continue
        seg = gloss_segments(fr, labels)
        if [s[0] for s in seg] != x["gloss"].split():
            continue
        src = np.array([int(p.stem.removeprefix("images")) - 1 for p in files])
        n = len(src)
        if n < 40:
            src = src[np.linspace(0, n - 1, 40, dtype=int)]
        elif n > 400:
            src = src[np.linspace(0, n - 1, 400, dtype=int)]
        else:
            u = n // 4 * 4
            src = src[(n - u) // 2 : (n - u) // 2 + u]
        rows = []
        for g, lo, hi in seg:
            k = np.flatnonzero((src >= lo) & (src < hi))
            if len(k) >= 4:
                rows.append((g, int(k[0]), int(k[-1]) + 1))
        out[i] = rows
    return out


def cut(f, lo, hi):
    t = np.linspace(lo, max(lo + 1, hi - 1), STEPS).clip(0, len(f) - 1)
    a = np.floor(t).astype(int)
    b = np.minimum(a + 1, len(f) - 1)
    w = (t - a)[:, None]
    return ((1 - w) * f[a] + w * f[b]).astype(np.float32)


class Net(torch.nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(d, 192, 3, padding=1), torch.nn.GELU(), torch.nn.Dropout(0.3),
            torch.nn.Conv1d(192, 192, 3, padding=1), torch.nn.GELU(), torch.nn.Flatten(), torch.nn.Dropout(0.4),
            torch.nn.Linear(192 * STEPS, 256), torch.nn.GELU(), torch.nn.Dropout(0.4), torch.nn.Linear(256, k),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


def fit(x, y, k, seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    net = Net(x.shape[2], k)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    epochs = 14
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(x) // 256 + 1))
    for _ in range(epochs):
        for ix in torch.randperm(len(x)).split(256):
            # Small jitter and Gaussian blur so that smooth generated motion is not penalised as such
            z = x[ix] + 0.05 * torch.randn_like(x[ix])
            if torch.rand(()) < 0.5:
                z = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(z.transpose(1, 2), (1, 1), "replicate"), 3, 1).transpose(1, 2)
            loss = torch.nn.functional.cross_entropy(net(z), y[ix], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def main():
    tr, va = split("phoenix", "train"), split("phoenix")
    lab, fr = alignments(ARCHIVE, "train")
    s_tr = spans(tr, "train", lab, fr)
    lab, fr = alignments(ARCHIVE, "dev")
    s_va = spans(va, "dev", lab, fr)
    count = collections.Counter(g for r in s_tr.values() for g, _, _ in r)
    vocab = sorted(g for g, n in count.items() if n >= 12)
    ix = {g: k for k, g in enumerate(vocab)}
    print("clips", len(s_tr), len(s_va), "segments", sum(count.values()), "classes", len(vocab), flush=True)
    keys = list(s_tr)
    t = tracks([tr.targets[i] for i in keys])
    x = np.stack([cut(f, lo, hi) for i, (_, f) in zip(keys, t) for g, lo, hi in s_tr[i] if g in ix])
    y = np.array([ix[g] for i in keys for g, lo, hi in s_tr[i] if g in ix])
    print("train tensor", x.shape, flush=True)
    nets = {"all": fit(x, y, len(vocab))}
    for name, sl in PART.items():
        nets[name] = fit(x[..., sl], y, len(vocab))
    vids = list(s_va)
    gt = dict(zip(vids, tracks([va.targets[i] for i in vids])))
    arms = {"gt": gt}
    for tag, src in (("v23", "phoenix_free"), ("codec", "phoenix_codec"), ("stage2", "phoenix_s2draw0"), ("one_step", "phoenix_ode1"), ("v23_draw1", "phoenix_draw1")):
        p = load(src)
        have = [i for i in vids if i in p]
        arms[tag] = dict(zip(have, tracks([p[i] for i in have])))
    prior = np.bincount(y, minlength=len(vocab))
    rows = []
    for tag, d in arms.items():
        for i, (b, f) in d.items():
            bg, fg = gt[i]
            if tag not in ("gt", "codec"):
                a, r = _fast_dtw_path(cost(b, bg))
            for g, lo, hi in s_va[i]:
                if g not in ix:
                    continue
                if tag in ("gt", "codec"):
                    u, v = lo, hi
                else:
                    m = (r >= lo) & (r < hi)
                    u, v = int(a[m].min()), int(a[m].max()) + 1
                row = dict(arm=tag, idx=i, gloss=g, n_train=count[g])
                for name, net in nets.items():
                    sl = PART.get(name, slice(None))
                    with torch.no_grad():
                        z = net(torch.as_tensor(cut(f, u, v)[None][..., sl]))[0].numpy()
                    row["rank_" + name] = int((z > z[ix[g]]).sum())
                    if name == "all":
                        row["guess"] = vocab[int(z.argmax())]
                # Generous search: every window of 0.7-1.4 x the true length near the aligned place
                n, best = max(4, v - u), 10**9
                w = max(2, round(0.15 * len(f)))
                cand = [(s, s + round(q * n)) for q in (0.7, 1.0, 1.4) for s in range(max(0, u - w), min(len(f) - 4, u + w) + 1, 2)]
                with torch.no_grad():
                    z = nets["all"](torch.as_tensor(np.stack([cut(f, *k) for k in cand])))
                best = int((z > z[:, ix[g]][:, None]).sum(1).min())
                row["rank_search"] = best
                # The same search for a wrong gloss drawn from the training frequencies
                wrong = int(np.random.default_rng(i * 1000 + lo).choice(len(vocab), p=prior / prior.sum()))
                row["rank_search_wrong"] = int((z > z[:, wrong][:, None]).sum(1).min())
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phoenix_signs.csv", index=False)
    sub = set(arms["codec"])
    for title, d in (("150 clips", df[df.idx.isin(sub)]), ("all", df[df.arm.isin(["gt", "v23"])])):
        print("\n", title)
        r = {}
        for tag, q in d.groupby("arm"):
            r[tag] = {f"{k[5:]}@1": 100 * (q[k] == 0).mean() for k in q if k.startswith("rank")} | {f"{k[5:]}@5": 100 * (q[k] < 5).mean() for k in ("rank_all", "rank_search", "rank_search_wrong")} | {"n": len(q)}
        print(pd.DataFrame(r).round(1).to_string())
    d = df[df.arm.isin(["gt", "v23"])].copy()
    d["freq"] = pd.cut(d.n_train, [0, 50, 200, 800, 10**6])
    print(d.groupby(["freq", "arm"], observed=True).agg(n=("idx", "size"), top1=("rank_all", lambda v: 100 * (v == 0).mean()), top5=("rank_all", lambda v: 100 * (v < 5).mean()), search1=("rank_search", lambda v: 100 * (v == 0).mean())).round(1).to_string())


if __name__ == "__main__":
    main()
