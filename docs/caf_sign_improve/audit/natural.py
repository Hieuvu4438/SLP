"""Can a small network tell the hands of a system from those of people, and by what? (classifier two-sample test, CPU, validation)

A fresh convolutional network sees windows of 32 frames: place of wrists and elbows from the pelvis, way the palms face, shape of the
fingers from the palm. It learns real against generated on 60 % of the clips, stops by 20 %, and is asked about the last 20 % (other
sentences). 50 = it cannot tell them apart, 100 = always (area under the ROC curve, %). Everything is smoothed a little first
(sigma 1 frame), so that the shaking of the pose estimate of real clips gives nothing away.
What it may look at:
  all        the window as it is
  movement   the window without its mean: not where the hands are but how they move
  slow/fast  movement below / above a period of 16 frames
  poses      single frames without their order
  arms, palms, fingers   single frames of this part only
usage: natural.py <corpus> <clips or 0> <system> ...      (the real clips are those of the validation split; "caf:codec" = real clips
after the codec: what a perfect generator would get)"""

import sys

import numpy as np
import torch
from common import split
from joblib import Parallel, delayed
from parts import outputs, state
from scipy.ndimage import gaussian_filter1d
from torch import nn

W, HOP = 32, 8


def frames(x):
    s = state(np.asarray(x, np.float32))
    n = len(s["wrist"])
    v = np.concatenate([s["wrist"].reshape(n, -1), s["elbow"].reshape(n, -1), 0.1 * s["palm"][..., :2].reshape(n, -1), s["tip"].reshape(n, -1)], 1)
    return gaussian_filter1d(v, 1.0, axis=0).astype(np.float32)


PART = dict(arms=slice(0, 12), palms=slice(12, 24), fingers=slice(24, None))


def windows(v, look):
    v = v[:, PART.get(look, slice(None))]
    if len(v) < W:
        return np.zeros((0, v.shape[1], 8 if look == "poses" or look in PART else W), np.float32)
    x = np.stack([v[i : i + W] for i in range(0, len(v) - W + 1, HOP)])
    if look == "poses" or look in PART:
        return x[:, ::8].reshape(-1, 1, v.shape[1]).repeat(8, 1).transpose(0, 2, 1)
    if look != "all":
        x = x - x.mean(1, keepdims=True)
    if look in ("slow", "fast"):
        low = gaussian_filter1d(x, 3.0, axis=1)
        x = low if look == "slow" else x - low
    return x.transpose(0, 2, 1)


def told_apart(real, made, groups, seed=0):
    """real, made: per clip an array of windows [n, channels, time]; groups: fold of every clip (0-5 learn, 6-7 stop, 8-9 test)"""
    torch.manual_seed(seed)
    fold = lambda which: [k for k, g in enumerate(groups) if g in which]  # noqa: E731
    sets = {}
    for n, which in dict(learn=range(6), stop=(6, 7), test=(8, 9)).items():
        x = [c[k] for c in (real, made) for k in fold(which)]
        y = [np.full(len(c[k]), t, np.float32) for t, c in enumerate((real, made)) for k in fold(which)]
        sets[n] = torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y))
    x, y = sets["learn"]
    m, s = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True).clamp_min(1e-6)
    net = nn.Sequential(nn.Conv1d(x.shape[1], 64, 5, 2, 2), nn.GELU(), nn.Dropout(0.2), nn.Conv1d(64, 96, 5, 2, 2), nn.GELU(), nn.Dropout(0.2), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(96, 1))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)

    def auc(n):
        net.eval()
        with torch.no_grad():
            p = torch.cat([net((q - m) / s)[:, 0] for q in sets[n][0].split(2048)]).numpy()
        net.train()
        t = sets[n][1].numpy() > 0
        r = np.empty(len(p))
        r[np.argsort(p, kind="stable")] = np.arange(1, len(p) + 1)
        return (r[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum())

    best, wait = (0.0, 0.5), 0
    for _ in range(30):
        for i in torch.randperm(len(x)).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(net((x[i] - m) / s)[:, 0], y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        now = auc("stop")
        if now > best[0] + 1e-3:
            best, wait = (now, auc("test")), 0
        else:
            wait += 1
            if wait == 4:
                break
    return 100 * best[1]


if __name__ == "__main__":
    c, many, *names = sys.argv[1:]
    sp = split(c)
    outs = {n: outputs(c, n, sp) for n in names}
    there = lambda o, i: i in o if isinstance(o, dict) else i < len(o)  # noqa: E731
    ids = [i for i in range(len(sp.inputs)) if len(sp.targets[i]) >= 40 and all(there(o, i) and len(o[i]) >= 8 for o in outs.values())]
    if int(many):
        ids = sorted(np.random.default_rng(0).choice(ids, min(int(many), len(ids)), replace=False).tolist())
    texts = sorted({sp.inputs[i]["text"] for i in ids})
    of = dict(zip(texts, np.random.default_rng(0).integers(10, size=len(texts))))
    groups = [int(of[sp.inputs[i]["text"]]) for i in ids]
    F = {n: Parallel(8)(delayed(frames)(o[i]) for i in ids) for n, o in {"real": sp.targets, **outs}.items()}
    LOOK = ("all", "movement", "slow", "fast", "poses", *PART)
    print(f"{c}, {len(ids)} clips: how well a small network tells them from real clips (AUC, %; 50 = not at all)\n{'':30s}" + " ".join(f"{q:>9s}" for q in LOOK), flush=True)
    torch.set_num_threads(6)
    for n in names:
        r = [np.mean([told_apart([windows(v, q) for v in F["real"]], [windows(v, q) for v in F[n]], groups, s) for s in (0, 1)]) for q in LOOK]
        print(f"  {n:28s}" + " ".join(f"{v:9.1f}" for v in r), flush=True)
