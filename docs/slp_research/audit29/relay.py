"""Six steps, six readers: does the path of the flow average the readers by itself? (validation, no training; processor or GPU)

The networks and the agreement below 1 Hz are those of crowd_label.py / together.py (sloop); the length of every clip is the one that Residual told.
  one     Residual at every step                                        crowd   all networks at every step, their mean below 1 Hz
  relay   one network at a step, in the order ORDER                     relaym  the same; below 1 Hz the mean of all the estimates so far
  onem    Residual at every step, below 1 Hz the mean of its own estimates so far
Every network keeps its own state (its own start), moved by what the group says, which costs no call.
usage: relay.py <corpus> <out folder> [modes=one,crowd,relay,relaym,onem] [first=<n>] [device=cpu threads=<n>] [batch=32]"""
import json
import sys
import time
from pathlib import Path

import kit
import numpy as np
import torch
from fast import body_hands, pairs
from kin import load, points
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.infer import CORPORA, Generator
from methods.articulator_flow.language import STAGGERED_SCHEDULE_6, sample_smooth_gp_noise, stable_seed, token_scale_ids
from methods.articulator_flow.model import SignAnchorFlow, layout
from methods.articulator_flow.plans import GAP
from methods.articulator_flow.prototypes import bridge

c, folder = sys.argv[1], Path(sys.argv[2])
opt = dict(a.split("=") for a in sys.argv[3:])
dev = opt.get("device", "cpu")
if dev == "cpu":
    torch.set_num_threads(int(opt.get("threads", 8)))
ORDER = dict(phoenix="v23,anchor,plain,residual_s1,residual_s1,residual", csl="v23,anchor,v23,anchor,residual,residual", how2sign="v23,anchor,plain,plain,residual,residual")[c].split(",")
CROWD = dict(phoenix="residual,residual_s1,v23,plain,anchor", csl="residual,v23,anchor", how2sign="residual,v23,plain,anchor")[c].split(",")
va = kit.split(c)
plans = [[a if isinstance(a, str) else a[0] for a in p] for p in json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]]
own = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
I = list(range(len(va.inputs)))
if int(opt.get("first", 10**9)) < len(I):
    I = sorted(np.random.default_rng(0).choice(I, int(opt["first"]), replace=False).tolist())
frames, texts, lang = {i: len(own[str(i)]) for i in I}, [x["text"] for x in va.inputs], CORPORA[c][1]


def network(n):
    if n != "v23":
        return Generator(f"outputs/caf_improve/ckpt/{c}/{n}.pt", dev)
    g = Generator(f"outputs/caf_improve/ckpt/{c}/{'plain' if c != 'csl' else 'residual'}.pt", dev)
    net = (SignAnchorFlow(0) if c == "csl" else g.net).to(dev).eval()
    net.load_v23(torch.load(f"outputs/chereme_anchor_flow/v23/bundles/caf_sign_v23_{c}.pt", map_location="cpu", weights_only=False)["llm"])
    g.net, g.planned, g.residual, g.spread, g.share = net, False, False, 1.0, []
    return g


def slower(x, tm, hz=1.0, rate=6.25):
    k = torch.arange(-6, 7, device=x.device).float()
    w = torch.exp(-0.5 * (k / (0.8326 / (2 * np.pi * hz) * rate)) ** 2)
    m = tm.float()[..., None]
    f = lambda z: torch.nn.functional.conv1d(z.transpose(1, 2).reshape(-1, 1, z.shape[1]), w[None, None], padding=6).reshape(len(z), z.shape[2], -1).transpose(1, 2)  # noqa: E731
    return f(x * m) / f(m).clamp_min(1e-6) * m


modes = opt.get("modes", "one,crowd,relay,relaym,onem").split(",")
G = {n: network(n) for n in dict.fromkeys(["residual", *(CROWD if "crowd" in modes else []), *(ORDER if "relay" in modes or "relaym" in modes else [])])}
g0 = G["residual"]
flow_calls = 0


@torch.no_grad()
def conditions(ids, tm, n, T, lg):
    z = [sample_smooth_gp_noise((1, k, g0.net.latent_dim), device=dev, ell=g0.net.gp_ell, generator=torch.Generator(dev).manual_seed(stable_seed(f"{c}:{va.inputs[i]['name']}")))[0] for i, k in zip(ids, n.tolist())]
    z, K = pad_sequence(z, batch_first=True), {}
    for q, g in G.items():
        anchor = src = None
        if g.planned:
            P = g.book.batch([plans[i] for i in ids], None, dev)
            R = g.net.read(*T, lg, P["sign"], P["pieces"], P["item"])
            a, e = layout(R["log_len"], P["item"], tm)
            anchor = g.net.anchors(R["state"], a, e, P["item"], tm, None)
            proto = g.net.prototypes(P["sign"], P["pieces"], None, lg, a, e, P["item"])
            src = None if proto is None else g.net.source(bridge(proto, P["sign"], g.book.index.get(GAP)), a, e, P["item"], tm)
        K[q] = anchor, src if g.residual else None, ((z if src is None else src + g.spread * z).float() * tm.float()[..., None])
    return K


@torch.no_grad()
def rollout(mode, K, T, lg, tm):
    """the latents of the last reader; a reader = one network at one step"""
    global flow_calls
    w = tm.float()[..., None]
    clock = torch.tensor(STAGGERED_SCHEDULE_6, device=dev)[:, token_scale_ids(tm.shape[1], dev).expand(len(tm), -1)]
    readers = [CROWD] * 6 if mode == "crowd" else [["residual"]] * 6 if mode[:3] == "one" else [[q] for q in ORDER]
    used = dict.fromkeys(q for r in readers for q in r)
    Y, body, past = {q: K[q][2] for q in used}, {q: None for q in used}, []
    for k in range(len(clock) - 1):
        t, u = clock[k], clock[k + 1]
        X = {q: G[q].net.flow(*T, lg, Y[q], t, tm, K[q][0], body[q], None, None, K[q][1]).float() for q in readers[k]}
        flow_calls += len(X)
        if mode == "crowd":
            m = sum(X.values()) / len(X)
            X = {q: v + slower(m - v, tm) for q, v in X.items()}
        else:
            x = X[readers[k][0]]
            past.append(x)
            if mode[-1] == "m":
                x = x + slower(sum(past) / len(past) - x, tm)
            X = dict.fromkeys(used, x)
        if k < len(clock) - 2:
            shared = None if mode == "crowd" else g0.feel(X[readers[k][0]], tm)
            body = {q: g0.feel(X[q], tm) if shared is None else shared for q in used}
            Y = {q: (v + (u - t)[..., None] * (X[q] - v) / (1 - t).clamp_min(1e-4)[..., None]) * w for q, v in Y.items()}
    return X["residual"] * w


order = sorted(I, key=lambda i: frames[i])
out, t0, size = {m: {} for m in modes}, time.time(), int(opt.get("batch", 32))
calls = dict.fromkeys(modes, 0)
for s in range(0, len(order), size):
    ids = order[s : s + size]
    T = g0.tok.encode_batch([texts[i] for i in ids], device=dev)
    lg = torch.full((len(ids),), lang, device=dev)
    n = torch.tensor([round(frames[i] / 4) for i in ids], device=dev)
    tm = torch.arange(int(n.max()), device=dev)[None] < n[:, None]
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        K = conditions(ids, tm, n, T, lg)
        for m in modes:
            flow_calls = 0
            y = rollout(m, K, T, lg, tm)
            calls[m] = flow_calls
            pose = g0.codec.decode(g0.scale.inverse(y, tm), tm, g0.fk).pose_133.float().cpu().numpy()
            out[m] |= {i: q[: 4 * k].copy() for i, q, k in zip(ids, pose, n.tolist())}
    print(f"{s + len(ids)} of {len(order)}  {time.time() - t0:.0f} s", flush=True)
o, b, h, names = load(c, "GT")
at = {int(i): u for u, i in enumerate(names)}
folder.mkdir(parents=True, exist_ok=True)
base = None
for m in modes:
    P = [out[m][i] for i in I]
    np.savez(folder / f"{c}_{m}.npz", **{str(i): p for i, p in zip(I, P)})
    x, y = (np.concatenate(q).astype(np.float32) for q in zip(*points([np.concatenate(P)])))
    s = body_hands(pairs(x, y, np.cumsum([0] + [len(p) for p in P]), b, h, o, np.arange(len(I)), np.array([at[i] for i in I])))
    base = s if base is None else base
    d = s - base
    e = 1.96 * d.std(0) / len(d) ** 0.5
    print(f"{c} {m:7s} calls {calls[m]:2d}  Body {s[:, 0].mean():.3f} ({d[:, 0].mean():+.3f}+-{e[0]:.3f})  Hands {s[:, 1].mean():.3f} ({d[:, 1].mean():+.3f}+-{e[1]:.3f})", flush=True)
print("finished")
