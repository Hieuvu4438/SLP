"""Two readers, one motion: networks that read the sentence differently agree on the clean motion at every step of the flow. (one GPU process,
validation, no training; the length of every clip is the one that Residual told, so A alone gives its stored scores)

Every network keeps its own state y (its own start and noise) and its own conditions. A step: each says the clean motion x1 it expects; the mean is what all
step towards, and what the 3D feedback shows to all.
  loop   the mean at every step
  last   every network goes its own way, the mean of the final latents
  wloop, wlast   the same, but every network keeps its own time: what the others say is first laid on its time line (alignment of the 3D states of
         the estimates, tokens of 4 frames), so a disagreement about WHEN is no disagreement about WHAT
usage: together.py <corpus> <A> <B>[,<C>...] [modes=A,B,last,loop] [first=<n>] [save=<tag>]       names of outputs/caf_improve/ckpt/<corpus>, or v23
"""
import json
import sys
import time

import kit
import numpy as np
import torch
from blend import lay
from fast import body_hands, pairs
from gpu_points import joints
from kin import load
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.infer import CORPORA, Generator
from methods.articulator_flow.language import STAGGERED_SCHEDULE_6, sample_smooth_gp_noise, stable_seed, token_scale_ids
from methods.articulator_flow.model import SignAnchorFlow, layout
from methods.articulator_flow.plans import GAP
from methods.articulator_flow.prototypes import bridge

c, A, others = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
opt = dict(a.split("=") for a in sys.argv[4:])
va = kit.split(c)
plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
own = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
I = list(range(len(va.inputs)))
if int(opt.get("first", 10**9)) < len(I):
    I = sorted(np.random.default_rng(0).choice(I, int(opt["first"]), replace=False).tolist())
frames = {i: len(own[str(i)]) for i in I}


def network(n):
    if n != "v23":
        return Generator(f"outputs/caf_improve/ckpt/{c}/{n}.pt", "cuda")
    # V23 = the plain network with the weights of the released bundle
    donor = "plain" if c != "csl" else None
    g = Generator(f"outputs/caf_improve/ckpt/{c}/{donor or 'residual'}.pt", "cuda")
    net = SignAnchorFlow(0) if donor is None else g.net
    net = net.to("cuda").eval()
    net.load_v23(torch.load(f"outputs/chereme_anchor_flow/v23/bundles/caf_sign_v23_{c}.pt", map_location="cpu", weights_only=False)["llm"])
    g.net, g.planned, g.residual, g.spread, g.share = net, False, False, 1.0, []
    return g


def laid(b_a, b_b, x_b, n):
    """x_b on the tokens of a, given the 3D states of both estimates"""
    out, i, j = torch.zeros_like(x_b), b_a.float().cpu().numpy(), b_b.float().cpu().numpy()
    for u, k in enumerate(n.tolist()):
        lo, hi = lay(i[u, :k].reshape(k, -1, 3), j[u, :k].reshape(k, -1, 3))
        c = torch.cat((torch.zeros_like(x_b[u, :1]), x_b[u, :k].float().cumsum(0).to(x_b.dtype)))
        lo, hi = torch.as_tensor(lo, device=c.device), torch.as_tensor(hi, device=c.device)
        out[u, :k] = (c[hi + 1] - c[lo]) / (hi - lo + 1)[:, None]
    return out


def agree(X, n, tm, warp):
    """what every network goes on with: the mean of all estimates, on its own time line"""
    X = {q: v.float() for q, v in X.items()}
    if not warp or len(X) == 1:
        y = sum(X.values()) / len(X)
        return {q: y for q in X}
    b = {q: spread3(g0.feel(v, tm)) for q, v in X.items()}
    return {q: (v + sum(laid(b[q], b[r], X[r], n) for r in X if r != q)) / len(X) for q, v in X.items()}


def spread3(b):
    """3D states as points [B,M,k*3] with zeros where the size is no multiple of 3"""
    return torch.nn.functional.pad(b.float(), (0, -b.shape[-1] % 3))


G = {n: network(n) for n in [A, *others]}
g0 = G[A]
lang = CORPORA[c][1]


@torch.no_grad()
def conditions(g, ids, n, tm, text, mask, lg):
    anchor = src = None
    if g.planned:
        P = g.book.batch([plans[i] for i in ids], None, g.dev)
        R = g.net.read(text, mask, lg, P["sign"], P["pieces"], P["item"])
        a, e = layout(R["log_len"], P["item"], tm)
        anchor = g.net.anchors(R["state"], a, e, P["item"], tm, None)
        proto = g.net.prototypes(P["sign"], P["pieces"], None, lg, a, e, P["item"])
        src = None if proto is None else g.net.source(bridge(proto, P["sign"], g.book.index.get(GAP)), a, e, P["item"], tm)
    z = []
    for i, k in zip(ids, n.tolist()):
        r = torch.Generator(g.dev).manual_seed(stable_seed(f"{c}:{va.inputs[i]['name']}"))
        z.append(sample_smooth_gp_noise((1, k, g.net.latent_dim), device=g.dev, ell=g.net.gp_ell, generator=r)[0])
    z = pad_sequence(z, batch_first=True)
    return anchor, src if g.residual else None, (z if src is None else src + g.spread * z).float()


@torch.no_grad()
def make(names, mode, batch=32):
    out = []
    for s in range(0, len(I), batch):
        ids = I[s:s + batch]
        text, mask = g0.tok.encode_batch([va.inputs[i]["text"] for i in ids], device=g0.dev)
        lg = torch.full((len(ids),), lang, device=g0.dev)
        n = torch.tensor([round(frames[i] / 4) for i in ids], device=g0.dev)
        tm = torch.arange(int(n.max()), device=g0.dev)[None] < n[:, None]
        w = tm.float()[..., None]
        with torch.autocast("cuda", torch.bfloat16):
            K = {q: conditions(G[q], ids, n, tm, text, mask, lg) for q in names}
            if mode in ("last", "wlast"):
                y = agree({q: G[q].net.rollout(text, mask, lg, tm, K[q][2], K[q][0], G[q].feel, base=K[q][1]) for q in names}, n, tm, mode[0] == "w")[names[0]]
            else:
                plan = torch.tensor(STAGGERED_SCHEDULE_6, device=g0.dev)[:, token_scale_ids(tm.shape[1], g0.dev).expand(len(tm), -1)]
                Y, body = {q: K[q][2] * w for q in names}, {q: None for q in names}
                for k in range(len(plan) - 1):
                    t, u = plan[k], plan[k + 1]
                    X = agree({q: G[q].net.flow(text, mask, lg, Y[q], t, tm, K[q][0], body[q], None, None, K[q][1]) for q in names}, n, tm, mode[0] == "w")
                    y = X[names[0]]
                    if k < len(plan) - 2:
                        body = {q: g0.feel(X[q], tm) for q in names}
                        Y = {q: (v + (u - t)[..., None] * (X[q] - v) / (1 - t).clamp_min(1e-4)[..., None]) * w for q, v in Y.items()}
            x = g0.codec.decode(g0.scale.inverse(y * w, tm), tm, g0.fk).pose_133.float().cpu().numpy()
        out += [q[:4 * k].copy() for q, k in zip(x, n.tolist())]
    return out


o, b, h, ids = load(c, "GT")
at = {int(i): u for u, i in enumerate(ids)}
K = np.array([at[i] for i in I])
real = np.array([np.linalg.norm(b[o[v]:o[v + 1], -2:].std(0), axis=-1) for v in K])
pace = np.array([np.linalg.norm(np.diff(b[o[v]:o[v + 1], -2:], axis=0), axis=-1).mean() for v in K])
print(c, len(I), "clips;", A, others, flush=True)
runs = {"A": ([A], "loop")}
for q in others:
    runs[f"{q} alone"] = ([q], "loop")
    runs[f"{q} last"] = ([A, q], "last")
    runs[f"{q} loop"] = ([A, q], "loop")
    runs[f"{q} wlast"] = ([A, q], "wlast")
    runs[f"{q} wloop"] = ([A, q], "wloop")
if len(others) > 1:
    runs["all last"], runs["all loop"] = ([A, *others], "last"), ([A, *others], "loop")
base, t0 = None, time.time()
for tag, (names, mode) in runs.items():
    if "modes" in opt and tag.split()[-1] not in opt["modes"].split(","):
        continue
    P = make(names, mode)
    off = np.cumsum([0] + [len(p) for p in P])
    x, y = joints(np.concatenate(P))
    s = body_hands(pairs(x, y, off, b, h, o, np.arange(len(I)), K))
    base = s if base is None else base
    d = s - base
    e = 1.96 * d.std(0) / len(d) ** .5
    amp = np.array([np.linalg.norm(x[off[u]:off[u + 1], -2:].std(0), axis=-1) for u in range(len(I))])
    fast = np.array([np.linalg.norm(np.diff(x[off[u]:off[u + 1], -2:], axis=0), axis=-1).mean() for u in range(len(I))]) / pace
    print(f"  {tag:24s} Body {s[:, 0].mean():.3f} ({d[:, 0].mean():+.3f}+-{e[0]:.3f})  Hands {s[:, 1].mean():.3f} ({d[:, 1].mean():+.3f}+-{e[1]:.3f})  amplitude {(amp / real.clip(1e-3)).clip(0, 4).mean():.2f}  wrist speed {np.median(fast):.2f}   {time.time() - t0:.0f} s", flush=True)
    if "save" in opt:
        np.savez(f"outputs/slp_research/review29/{c}_{opt['save']}_{tag.replace(' ', '_')}.npz", **{str(i): p for i, p in zip(I, P)})
print("finished")
