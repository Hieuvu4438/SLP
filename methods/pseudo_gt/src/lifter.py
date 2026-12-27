"""Reads the depth of signing from the front view, taught by the two-camera skeletons of How2Sign. (one GPU process)

Input: the detector's 2D points of a clip (any corpus). Output: every body and hand point relative to the middle of the shoulders in 3D, and for each axis
the error the network expects (a Laplace scale), so that a later fit knows what to trust.
The teacher is seen through virtual cameras (other heights, distances and turns), because CSL-Daily and PHOENIX were not filmed like How2Sign.
A name with "unseen" leaves out signers 1, 2 and 3 of the training split; they are the test persons in the validation split.
usage: lifter.py train [name] [steps] ; lifter.py apply <name> <corpus> <split>
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, how2sign_signer  # noqa: E402

BODY, FACE, HAND = list(range(11)), [23 + i for i in (0, 4, 8, 12, 16, 30, 48, 54, 51, 57)], list(range(91, 133))
SEE = np.array(BODY + FACE + HAND)  # what the network reads
TELL = np.array(BODY + HAND)  # what it predicts in 3D
FLIP = np.arange(133)
for a, b in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)):
    FLIP[[a, b]] = b, a
FLIP[91:112], FLIP[112:133] = np.arange(112, 133), np.arange(91, 112)
_f = {0: 16, 4: 12, 48: 54}
for a, b in _f.items():
    FLIP[[23 + a, 23 + b]] = 23 + b, 23 + a
UNIT = 0.33  # metres (in the scale of two_camera.py) of one output unit, about a shoulder width


def normal(p, c):
    """pixels -> units of the clip's shoulder width around the clip's middle; also returns (centre, width)"""
    ok = np.minimum(c[:, 5], c[:, 6]) > 2
    ok = ok if ok.any() else np.ones(len(p), bool)
    w = np.percentile(np.linalg.norm(p[ok, 5] - p[ok, 6], axis=-1), 80)
    m = np.median((p[ok, 5] + p[ok, 6]) / 2, 0)
    return (p - m) / w, m, w


class Lifter(nn.Module):
    def __init__(self, d=384, n=8, heads=6):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(len(SEE) * 3, d), nn.GELU(), nn.Linear(d, d))
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(TELL) * 6))

    def forward(self, p, c, t, pad=None):
        """p [B,T,63,2], c [B,T,63] in 0..1, t [B,T] in units of 1/25 s"""
        x = torch.cat([(p * (c[..., None] > 0)).flatten(2), c], -1)
        e = t[..., None] * self.freq
        h = self.net(self.inp(x) + torch.cat([e.sin(), e.cos()], -1), src_key_padding_mask=pad)
        y = self.out(h).view(*h.shape[:2], len(TELL), 6)
        return y[..., :3], y[..., 3:].clamp(-6, 2)


def load(split):
    """clips with both the front points and the two-camera skeleton"""
    rows = []
    for f in sorted((OUT / "observations/how2sign" / split / "two_camera").glob("*.npz")):
        z, k = np.load(f), np.load(OUT / "observations/how2sign" / split / "points" / f.name)
        t = z["frame"]
        if len(t) < 32:
            continue
        x, c, g = z["points"].astype(np.float32), z["conf"].astype(np.float32), z["gap"]
        rows.append(dict(name=f.stem, p=k["points"][t].astype(np.float32), pc=k["conf"][t].astype(np.float32), x=x, ok=(c > 3.5) & (g < 0.03) & (np.abs(x[..., 2] - np.median(x[:, 5:7, 2])) < 1.2)))
    return rows


def sample(r, T, rng):
    """one training window: 2D input (real front camera or a virtual one), 3D target, which targets count"""
    n = len(r["p"])
    step = rng.choice([1, 1, 1, 2])
    a = rng.integers(0, max(1, n - T * step + 1))
    q = slice(a, a + T * step, step)
    x, ok, pc = r["x"][q].copy(), r["ok"][q].copy(), r["pc"][q].copy()
    if not (ok[:, 5] & ok[:, 6]).any():
        return None
    p = r["p"][q].copy()
    if rng.random() < 0.6:  # a virtual camera
        c = np.median(x[:, 5:7].mean(1), 0)
        ang = rng.normal(0, [0.2, 0.2, 0.06])
        from scipy.spatial.transform import Rotation

        x = ((x - c) @ Rotation.from_euler("xyz", ang).as_matrix().T).astype(np.float32)
        D = np.exp(rng.uniform(np.log(1.2), np.log(6.0)))
        p = x[..., :2] / np.maximum(1 + x[..., 2:] / D, 0.3) * 600
        pc = np.where(ok, pc, 0)
        p[~ok] = 0
        x[..., 2] += D  # only differences count
    p, _, w = normal(p, pc)
    p = p + rng.normal(0, rng.choice([0.003, 0.01, 0.02]), p.shape)
    both = ok[:, 5] & ok[:, 6]
    y = (x - x[:, 5:7].mean(1, keepdims=True)) / UNIT
    ok &= both[:, None]
    if rng.random() < 0.5:  # mirror
        p, y = p[:, FLIP] * [-1, 1], y[:, FLIP] * [-1, 1, 1]
        pc, ok = pc[:, FLIP], ok[:, FLIP]
    pc = np.clip(pc / 6, 0, 1)
    for h in (slice(91, 112), slice(112, 133)):  # a hand lost for a while
        if rng.random() < 0.2:
            s = rng.integers(0, len(pc))
            pc[s : s + rng.integers(1, 20), h] = 0
    P, C, Y, K, M = np.zeros((T, len(SEE), 2)), np.zeros((T, len(SEE))), np.zeros((T, len(TELL), 3)), np.zeros((T, len(TELL)), bool), np.ones(T, bool)
    m = len(p)
    P[:m], C[:m], Y[:m], K[:m], M[:m] = p[:, SEE], pc[:, SEE], y[:, TELL], ok[:, TELL], False
    return P, C, Y, K, M, np.arange(T) * float(step)


def loss_of(net, b):
    P, C, Y, K, M, t = b
    y, s = net(P, C, t, M)
    e = (y - Y).abs()
    nll = (e * torch.exp(-s) + s) * K[..., None]
    n = K.sum().clamp(min=1)
    return nll.sum() / n / 3, (e * K[..., None]).sum((0, 1, 2)) / n * UNIT * 100


def train(name="lifter", steps=12000, T=96, B=64):
    torch.manual_seed(0)
    data = [r for r in load("train") if "unseen" not in name or how2sign_signer(r["name"]) not in (1, 2, 3)]
    val = load("val")
    print(len(data), "training clips", sum(len(r["p"]) for r in data), "frames;", len(val), "validation clips", flush=True)
    rng = np.random.default_rng(0)
    w = np.array([len(r["p"]) for r in data], float)
    w /= w.sum()
    net = Lifter().cuda()
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.02, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, i / 500) * 0.5 * (1 + np.cos(np.pi * min(1, i / steps))))
    gather = lambda L: [torch.from_numpy(np.stack(a)).cuda() if a[0].dtype == bool else torch.from_numpy(np.stack(a)).float().cuda() for a in zip(*L)]  # noqa: E731
    from concurrent.futures import ThreadPoolExecutor

    def batch(seed):
        g = np.random.default_rng(seed)
        out = []
        while len(out) < B:
            s = sample(data[g.choice(len(data), p=w)], T, g)
            if s is not None:
                out.append(s)
        return out

    t0, log = time.time(), []
    with ThreadPoolExecutor(4) as pool:
        ahead = [pool.submit(batch, i) for i in range(8)]
        for i in range(steps):
            b = gather(ahead.pop(0).result())
            ahead.append(pool.submit(batch, i + 8))
            with torch.autocast("cuda", torch.bfloat16):
                l, e = loss_of(net, b)
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1 - min(0.999, (1 + i) / (10 + i))) if v.is_floating_point() else ema[k].copy_(v)
            log.append([float(l), *e.tolist()])
            if (i + 1) % 1000 == 0:
                print(i + 1, "loss %.3f, error across/up/depth %.2f %.2f %.2f cm" % tuple(np.mean(log[-500:], 0)), round((time.time() - t0) / 60, 1), "min", flush=True)
    folder = OUT / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(ema, folder / "model.pt")
    json.dump(dict(steps=steps, T=T, B=B, clips=len(data)), open(folder / "info.json", "w"))
    del rng


@torch.no_grad()
def predict(net, points, conf, fps=25.0, T=96):
    """[N,133,2] pixels -> (3D relative to the middle of the shoulders [N,53,3] in metres, expected error [N,53,3] in metres); windows overlap by half"""
    p, _, _ = normal(points.astype(np.float64), conf)
    P, C = torch.from_numpy(p[:, SEE]).float().cuda(), torch.from_numpy(np.clip(conf[:, SEE] / 6, 0, 1)).float().cuda()
    n, out, w = len(p), 0, 0
    y, s, k = torch.zeros(n, len(TELL), 3, device="cuda"), torch.zeros(n, len(TELL), 3, device="cuda"), torch.zeros(n, 1, 1, device="cuda")
    for a in range(0, max(1, n - T // 2), T // 2):
        q = slice(max(0, min(a, n - T)), min(n, max(0, min(a, n - T)) + T))
        t = torch.arange(q.stop - q.start, device="cuda")[None] * 25.0 / fps
        u, v = net(P[q][None], C[q][None], t)
        h = torch.hann_window(q.stop - q.start + 2, device="cuda")[1:-1, None, None] + 1e-3
        y[q] += u[0] * h
        s[q] += v[0].exp() * h
        k[q] += h
    return (y / k * UNIT).cpu().numpy(), (s / k * UNIT).cpu().numpy()


def network(name):
    net = Lifter().cuda().eval()
    net.load_state_dict(torch.load(OUT / "models" / name / "model.pt", weights_only=True))
    return net


def apply(name, corpus_name, split):
    fps = {"csl": 30.0, "how2sign": 24.0, "sgnify": 30.0}[corpus_name]
    net, to = network(name), OUT / "observations" / corpus_name / split / name
    to.mkdir(parents=True, exist_ok=True)
    F_ = sorted((OUT / "observations" / corpus_name / split / "points").glob("*.npz"))
    for f in F_:
        k = np.load(f)
        x, s = predict(net, k["points"], k["conf"].astype(np.float64), fps)
        np.savez(to / f.name, points=x.astype(np.float32), doubt=s.astype(np.float16))
    print("done", len(F_), "clips")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(*sys.argv[2:3], *(int(v) for v in sys.argv[3:4]))
    else:
        apply(*sys.argv[2:5])
