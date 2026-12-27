"""Shared helpers for the redesign pilots (train and validation splits only, never test).

pack(c)          motion, joints and sign windows of a corpus as flat tensors
score(c, preds)  SOKE Body/Hand DTW, sign recall by two readers, amplitude; same lengths for every system
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("outputs/slp_redesign")
WIN = Path("outputs/chereme_anchor_flow/ses")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BODY = [12, 16, 17, 18, 19, 20, 21, 59, 58, 57, 56, 55]  # SOKE upper-body joints


def fk_model(device=DEV):
    from methods.chereme_anchor_flow.geometry import KinemaSMPLX

    return KinemaSMPLX().to(device).eval()


def joints(fk, x):
    """[..., 133] -> body [..., 12, 3] relative to the pelvis, hands [..., 2, 21, 3] relative to the wrists."""
    j, lh, rh = fk.forward_soke(x)
    hands = torch.stack((lh - lh[..., :1, :], rh - rh[..., :1, :]), -3)
    return j[..., BODY76, :] - j[..., :1, :], hands


def angles(fk, x):
    """stored poses [T,133], which are normalised numbers -> true axis-angle of 41 joints (neck to fingertips, jaw), 10 numbers of the
    face. Only these may be turned as rotations"""
    a = np.asarray(x, np.float64) * fk.std.cpu().numpy() + fk.mean.cpu().numpy()
    a[:, :123] += fk.pose_mean41.cpu().numpy().reshape(-1)
    return a


def numbers(fk, a):
    """the way back"""
    a = np.array(a, np.float64)
    a[:, :123] -= fk.pose_mean41.cpu().numpy().reshape(-1)
    return ((a - fk.mean.cpu().numpy()) / fk.std.cpu().numpy()).astype(np.float32)


def between(fk, x, y, w):
    """w of the way from x to y, every joint along the shortest rotation, the face in its numbers"""
    from scipy.spatial.transform import Rotation as R

    a, b = angles(fk, x), angles(fk, y)
    p, q = (R.from_rotvec(z[:, :123].reshape(-1, 3)) for z in (a, b))
    turned = (p * R.from_rotvec(w * (p.inv() * q).as_rotvec())).as_rotvec().reshape(len(a), 123)
    return numbers(fk, np.concatenate([turned, (1 - w) * a[:, 123:] + w * b[:, 123:]], 1))


def _body76():
    from slp.evaluation.smplx_fk import UPPER_BODY_IDX

    return list(UPPER_BODY_IDX)


BODY76 = _body76()


def split(c, name="val"):
    from common import split as f

    return f(c, name)


@torch.no_grad()
def pack(c, name="train"):
    """dict(X [N,133], body [N,12,3], hands [N,2,21,3], off [n+1], ok [N,2], gloss, windows, signer, texts, names)"""
    f = ROOT / "cache" / f"{c}_{name}.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    sp = split(c, name)
    seqs = [np.asarray(sp.targets[i], np.float32) for i in range(len(sp.inputs))]
    off = np.r_[0, np.cumsum([len(s) for s in seqs])]
    x = torch.from_numpy(np.concatenate(seqs))
    fk = fk_model()
    big = len(x) > 3e6  # How2Sign: joints are computed per batch instead of being stored
    b, h, ok = [], [], []
    for s in range(0, len(x), 20000):
        t = x[s : s + 20000].to(DEV)
        if not big:
            p, q = joints(fk, t)
            b.append(p.cpu())
            h.append(q.cpu())
        ok.append((fk.unnormalize(t)[:, 30:120].reshape(-1, 2, 45).abs().amax(-1) >= 1e-5).cpu())
    d = dict(X=x, **({} if big else dict(body=torch.cat(b), hands=torch.cat(h))), ok=torch.cat(ok), off=off, names=[q["name"] for q in sp.inputs], texts=[q["text"] for q in sp.inputs], gloss=[q.get("gloss", "").split() for q in sp.inputs])
    if name == "train" and (WIN / f"{c}_windows.pt").exists():
        w = torch.load(WIN / f"{c}_windows.pt", weights_only=False)
        assert w["names"] == d["names"]
        d["signer"] = w["signer"]
        d["windows"] = [[(g, round(a * len(s)), max(round(a * len(s)) + 1, round(e * len(s)))) for g, a, e in q] for q, s in zip(w["windows"], seqs)]
    torch.save(d, f)
    return d


def frames(c):
    """Clip lengths predicted from text by V23; used for every system so that none gains from length."""
    from common import load

    z = load(f"{c}_free")
    return [len(z[i]) for i in range(len(z))]


class Judge:
    """The two gloss readers of proposal15 (trained on ground-truth motion only)."""

    def __init__(self, c, tags=("judge", "reader")):
        from common import OUT
        from score_arm import reader

        self.net = {t: reader(OUT / f"{c}_{t}.pt") for t in tags if (OUT / f"{c}_{t}.pt").exists()}

    def __call__(self, fk, seqs, gloss):
        from recog import align, batched, decode

        ft = batched(fk, seqs)
        out = {}
        for t, (net, ix) in self.net.items():
            hyp = decode(net, ft)
            ref = [[ix.get(g, -1) for g in r] for r in gloss]
            out[t] = np.array([len(align(h, r)[1]) for h, r in zip(hyp, ref)])
        return out


@torch.no_grad()
def dtw(fk, p, g, chunk=40):
    """SOKE DTW-JPE body and hand per clip (same numbers as slp.evaluation, checked in main)."""
    from slp.evaluation.metrics import dtw_cost

    out = []
    for s in range(0, len(p), chunk):
        a, b = p[s : s + chunk], g[s : s + chunk]
        ja, ha = joints(fk, torch.as_tensor(np.concatenate(a)).float().to(DEV))
        jb, hb = joints(fk, torch.as_tensor(np.concatenate(b)).float().to(DEV))
        ia, ib = np.r_[0, np.cumsum([len(q) for q in a])], np.r_[0, np.cumsum([len(q) for q in b])]
        for k in range(len(a)):
            u, v = slice(ia[k], ia[k + 1]), slice(ib[k], ib[k + 1])

            def cost(x, y):
                return torch.cdist(x[u].transpose(0, 1).double(), y[v].transpose(0, 1).double()).mean(0).cpu().numpy()

            out.append([dtw_cost(cost(ja, jb))[0]] + [dtw_cost(cost(ha[:, i], hb[:, i]))[0] for i in (0, 1)])
    out = np.array(out)
    return out[:, 0], out[:, 1:].mean(1)


class Scorer:
    """Fast validation scores; the official evaluator is used for every number that is reported."""

    def __init__(self, c, fk=None, sub=None):
        self.c, self.fk = c, fk or fk_model()
        va = split(c)
        self.ids = list(range(len(va.inputs))) if sub is None else list(sub)
        self.gt = [np.asarray(va.targets[i], np.float32) for i in self.ids]
        self.gloss = [va.inputs[i].get("gloss", "").split() for i in self.ids]
        self.judge = Judge(c)
        self.n = np.array([len(g) for g in self.gloss])
        self.wg = [self.wrists(x) for x in self.gt]

    @torch.no_grad()
    def wrists(self, x):
        b, _ = joints(self.fk, torch.as_tensor(np.asarray(x)).float().to(DEV))
        return (b[:, 5:7] - b[:, :1]).cpu().numpy()

    def __call__(self, name, p, extra=None):
        p = [np.asarray(x, np.float32) for x in p]
        body, hand = dtw(self.fk, p, self.gt)
        hits = self.judge(self.fk, p, self.gloss)
        w = [self.wrists(x) for x in p]

        def rms(z):
            return np.sqrt(((z - z.mean(0)) ** 2).sum(-1).mean(0))

        amp = np.array([rms(a) / np.maximum(rms(b), 1e-4) for a, b in zip(w, self.wg)])
        spd = [np.linalg.norm(np.diff(a, axis=0), axis=-1).mean(0) / np.maximum(np.linalg.norm(np.diff(b, axis=0), axis=-1).mean(0), 1e-4) for a, b in zip(w, self.wg)]
        r = dict(corpus=self.c, name=name, body=float(body.mean()), hand=float(hand.mean()), **{t: 100 * float(h.sum() / self.n.sum()) for t, h in hits.items()}, amp_l=float(np.median(amp[:, 0])), amp_r=float(np.median(amp[:, 1])), spd_r=float(np.median(np.array(spd)[:, 1])), length=sum(map(len, p)) / sum(map(len, self.gt)), **(extra or {}))
        with open(ROOT / "scores.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        self.last = dict(body=body, hand=hand, **hits)
        return r


def save(name, seqs):
    np.savez(ROOT / "pred" / f"{name}.npz", **{str(i): np.asarray(s, np.float32) for i, s in enumerate(seqs)})


def load(name):
    z = np.load(ROOT / "pred" / f"{name}.npz")
    return [z[str(i)] for i in range(len(z.files))]


def main(c):
    """Check the fast scores against the official evaluator on stored V23 output."""
    import common

    from slp.evaluation import evaluate

    s = Scorer(c)
    s("gt", s.gt)
    z = common.load(f"{c}_free")
    p = [z[i] for i in s.ids]
    s("v23", p)
    print("official", evaluate(p, s.gt, ["soke_dtw_jpe_body", "soke_dtw_jpe_hand"]))
    for name in ("train", "val"):
        d = pack(c, name)
        print(name, d["X"].shape, len(d["names"]), collections.Counter(d.get("signer", [])).most_common(3))


if __name__ == "__main__":
    main(sys.argv[1])
