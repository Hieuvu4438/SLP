"""Liveliness without counting jitter, and distance to real motion in the feature space of the gloss readers. (CPU)

speed/amplitude  medians over clips of the ratio to the reference, raw and after a 3 Hz low-pass on both sides
fgd              Frechet distance between reader features of generated and reference frames (two readers; How2Sign: word
                 readers); lower is better
spread           feature standard deviation relative to the reference
still_l/_r       share of frames in which the wrist moves slower than 2 cm/s on average over half a second
usage: lively.py <corpus> <system> [...]
"""

import json
import sys

import numpy as np
import torch
from jitter import low
from kit import DEV, ROOT, fk_model, joints, pack
from parts import outputs
from scipy.linalg import sqrtm


@torch.no_grad()
def feats(net, fs):
    """Reader activations before the output layer, at stride 4."""
    from recog import collate

    keep, out = [], []
    h = net.out.register_forward_pre_hook(lambda m, a: keep.append(a[0].detach()))
    for s in range(0, len(fs), 32):
        x, v = collate(fs[s : s + 32])
        _, n = net(x, v)
        z = keep.pop()
        out += [z[i, : int(k)].cpu().numpy() for i, k in enumerate(n)]
    h.remove()
    return np.concatenate(out)


def frechet(a, b):
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    s = sqrtm(ca @ cb)
    return float(((ma - mb) ** 2).sum() + np.trace(ca + cb - 2 * np.real(s)))


@torch.no_grad()
def wrists(fk, x):
    b, _ = joints(fk, torch.as_tensor(np.asarray(x, np.float32)).to(DEV))
    return (b[:, 5:7] - b[:, :1]).cpu().numpy()


def motion(w):
    v = np.linalg.norm(np.diff(w, axis=0), axis=-1)
    amp = np.sqrt(((w - w.mean(0)) ** 2).sum(-1).mean(0))
    k = np.ones(12) / 12
    slow = [np.mean(np.convolve(v[:, i] * 25, k, "same") < 0.02) for i in (0, 1)] if len(v) >= 12 else [0.0, 0.0]
    return v.mean(0), amp, np.array(slow)


def main(c, *names):
    from common import split
    from recog import batched
    from retrieve import readers

    fk, sp = fk_model(), split(c)
    nets = {t: n for t, (n, _) in readers(c).items()}
    gt = outputs(c, "GT", sp)
    ids = sorted(gt)
    G = {t: feats(n, batched(fk, [np.asarray(gt[i], np.float32) for i in ids])) for t, n in nets.items()}
    ref = {i: [motion(w) for w in (wrists(fk, gt[i]), low(wrists(fk, gt[i]), 3))] for i in ids}
    tr = pack(c, "train")
    rng = np.random.default_rng(0)
    real = [tr["X"][tr["off"][i] : tr["off"][i + 1]].numpy() for i in rng.choice(len(tr["names"]), len(ids), replace=False)]
    print("real training clips", {t: round(frechet(feats(n, batched(fk, real)), G[t]), 2) for t, n in nets.items()}, flush=True)
    path = ROOT / f"lively_{c}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        p = outputs(c, name, sp)
        k = [i for i in ids if i in p]
        r = dict(n=len(k))
        F = {t: feats(n, batched(fk, [np.asarray(p[i], np.float32) for i in k])) for t, n in nets.items()}
        for t in nets:
            r["fgd_" + t] = frechet(F[t], G[t])
            r["spread_" + t] = float(np.mean(F[t].std(0) / G[t].std(0)))
        w = {i: wrists(fk, p[i]) for i in k}
        for j, tag in enumerate(("raw", "low")):
            m = [motion(low(w[i], 3) if j else w[i]) for i in k]
            for q, what in enumerate(("speed", "amp")):
                z = np.array([a[q] / np.maximum(ref[i][j][q], 1e-4) for a, i in zip(m, k)])
                r[f"{what}_{tag}"] = np.median(z, 0).round(3).tolist()
            if j:
                r["still"] = np.mean([a[2] for a in m], 0).round(3).tolist()
        res[name] = r
        print(name, {a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()}, flush=True)
        path.write_text(json.dumps(res))
    print("reference still share", np.mean([ref[i][1][2] for i in ids], 0).round(3))


if __name__ == "__main__":
    main(*sys.argv[1:])
