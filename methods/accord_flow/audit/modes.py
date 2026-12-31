"""What the agreement of the readings does inside one trained network. (one GPU process, validation; diagnosis, not the reported score)

Every mode gets the clip lengths of the control, so that only the motion differs. Body and Hands as in the DTW-JPE of the protocol, amplitude and
speed of the wrists against the reference, and the scores after the motion was spread to the amplitude of the control (moving less lowers DTW-JPE):
one factor for each of the 12 body joints (wrists are [5:7], not the last two), another for the hands around their wrists.

Two rows answer what else could explain a gain (AGY, lab round accord): `words` from noise of its own instead of the noise of `plan`, and `plan` twice from
two noises, which costs as many passes as two readings but reads the sentence in one way only.
usage: modes.py <corpus> <checkpoint> [save=<folder>] [first=<n>]     PYTHONPATH: . src docs/slp_research/audit29 docs/caf_sign_improve/audit docs/slp_redesign/audit
"""
import json
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from fast import body_hands, pairs
from gpu_points import joints
from kin import load

from methods.accord_flow.accord import accord
from methods.accord_flow.infer import Generator
from methods.accord_flow.language import STAGGERED_SCHEDULE_6, sample_smooth_gp_noise, token_scale_ids

c, path = sys.argv[1:3]
opt = dict(q.split("=") for q in sys.argv[3:])
va = kit.split(c)
plans = json.load(open(f"outputs/sign_residual_flow/plans/{c}.json"))["val"]
own = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
clips = list(range(len(va.inputs)))[: int(opt.get("first", 10**9))]
o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
K, r = np.array([at[i] for i in clips]), np.arange(len(clips))
size = lambda x, p: np.array([np.linalg.norm(x[p[u]:p[u + 1], 5:7].std(0), axis=-1) for u in range(len(p) - 1)])  # noqa: E731
pace = lambda x, p: np.array([np.linalg.norm(np.diff(x[p[u]:p[u + 1], 5:7], axis=0), axis=-1).mean() for u in range(len(p) - 1)])  # noqa: E731
turn = lambda y, p: np.mean([np.linalg.norm(y[p[u]:p[u + 1]].reshape(p[u + 1] - p[u], -1, 3).std(0), axis=-1).mean() for u in range(len(p) - 1)])  # noqa: E731
reach = lambda x, p: np.mean([np.linalg.norm(x[p[u]:p[u + 1]].std(0), axis=-1) for u in range(len(p) - 1)], 0).clip(1e-5)  # noqa: E731
real = np.stack([size(b, o)[k] for k in K]).clip(1e-3)
fast = pace(b, o)[K]


def spread(p, x, s):
    out = x.copy()
    for u in range(len(p) - 1):
        m = x[p[u]:p[u + 1]].mean(0, keepdims=True)
        out[p[u]:p[u + 1]] = m + s * (x[p[u]:p[u + 1]] - m)
    return out


def row(tag, P, base=None):
    """base = scores and amplitude of the control -> the differences to it"""
    p = np.cumsum([0] + [len(x) for x in P])
    x, y = joints(np.concatenate(P))
    s, a, f = body_hands(pairs(x, y, p, b, h, o, r, K)), (size(x, p) / real).clip(0, 4).mean(), turn(y, p)
    m = reach(x, p)
    v = np.median(pace(x, p) / fast)
    t = f"  {tag:34s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}  amplitude {a:.3f}  wrist speed {v:.2f}"
    if base:
        d = s - base[0]
        e = 1.96 * d.std(0) / len(d) ** .5
        z = body_hands(pairs(spread(p, x, (base[3] / m)[None, :, None].astype(np.float32)), spread(p, y, base[2] / f), p, b, h, o, r, K)) - base[0]
        t += f"  ({d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f})  hands {f / base[2]:.2f}  as large as the control ({z[:, 0].mean():+.3f} {z[:, 1].mean():+.3f}; +-{1.96 * z[:, 0].std() / len(z) ** .5:.3f} {1.96 * z[:, 1].std() / len(z) ** .5:.3f})"
    print(t, flush=True)
    return s, a, f, m


g = Generator(path, "cuda")
usual = g.net.generate


def fresh(like, seed=1):
    return sample_smooth_gp_noise(tuple(like.shape), device=like.device, ell=g.net.gp_ell, generator=torch.Generator(like.device).manual_seed(seed))


def apart(text, mask, lang, tok, start, *rest):
    """`words` starts from noise of its own, as in training"""
    return usual(text, mask, lang, tok, start | {"words": fresh(start["words"])}, *rest)


def twice(text, mask, lang, tok, start, anchor, feel, base, hz, agree):
    """`plan` twice, from two noises; the slow parts agree at every step"""
    n, w, net = tok.shape[1], tok.float()[..., None], g.net
    clock = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, token_scale_ids(n, tok.device).expand(len(tok), -1)]
    y, body = [start["plan"].float() * w, (base + g.spread * fresh(base)).float() * w], [None, None]
    for k in range(len(clock) - 1):
        t, u = clock[k], clock[k + 1]
        x1 = accord([net.estimate("plan", text, mask, lang, q, t, tok, anchor, s, base) for q, s in zip(y, body)], tok, hz)
        if k == len(clock) - 2:
            return {"plan": x1[0] * w}
        body = [feel(x, tok) for x in x1]
        y = [(q + (u - t)[..., None] * (x - q) / (1 - t).clamp_min(1e-4)[..., None]) * w for q, x in zip(y, x1)]


MODES = {"plan alone": dict(readings=["plan"])}
if "words" in g.net.readings:
    MODES |= {"words alone": dict(readings=["words"], show="words"), "agree on the slow part, each step": {}, "agree on everything, each step": dict(hz=None),
              "agree on the slow part, at the end": dict(agree="end"), "words shown, slow part agreed": dict(show="words"),
              "words from its own noise": dict(way=apart), "plan twice, slow part agreed": dict(readings=["plan"], way=twice)}
print(c, len(clips), "clips", path)
base = row("control (Residual)", [own[str(i)] for i in clips])
first = None
for tag, o_ in MODES.items():
    g.net.generate = o_.pop("way", usual)
    P = g([va.inputs[i] for i in clips], [plans[i] for i in clips], frames=[len(own[str(i)]) for i in clips], **o_)
    s = row(tag, P, base)[0]
    if first is None:
        first = s
    else:
        d = s - first
        e = 1.96 * d.std(0) / len(d) ** .5
        print(f"  {'':34s} against plan alone ({d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f})", flush=True)
    if "save" in opt:
        Path(opt["save"]).mkdir(parents=True, exist_ok=True)
        np.savez(Path(opt["save"]) / f"{tag.replace(' ', '_').replace(',', '')}.npz", **{str(i): q for i, q in zip(clips, P)})
print("finished")
