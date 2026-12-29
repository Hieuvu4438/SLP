"""How far does a sign have to look? The frozen Residual signs every sign of a plan with a part of the truth only. (one GPU process, validation, no training)

Every sign k is made once with its neighbours up to distance w as they are, and with ALL other signs and the sentence taken from another
validation sentence (the donor). Time line, length and noise stay those of Residual. The tokens of sign k are cut out and the pieces of all signs joined,
so that the official cost of a whole clip tells what the hidden part of the context was worth for how a sign is made.
  w = full     as Residual
  w = text     the plan is whole, only the sentence is another one
  w = 2, 1, 0  neighbours that are true
  w = -1       nothing is true: the scale of the numbers above
  donors=<D>   mean over D donors (in latent space): takes the influence of the wrong context away
split=train: clips the network has learned from, with the plan, borders and length it was taught (the prototypes then hold the clip itself).
A network that recalls whole sentences needs the far context there and not on validation.
usage: reach.py <corpus> <run> [donors=1] [first=<n>] [split=val]
"""
import json
import sys
import time

import kit
import numpy as np
import torch
from fast import body_hands, pairs
from gpu_points import joints
from kin import load

from methods.articulator_flow.infer import CORPORA, Generator
from methods.articulator_flow.model import layout

c, run = sys.argv[1:3]
opt = dict(a.split("=") for a in sys.argv[3:])
D, few, modes = int(opt.get("donors", 1)), int(opt.get("first", 10**9)), opt.get("w", "full,text,2,1,0").split(",")
split = opt.get("split", "val")
va = kit.split(c, split)
plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))[split]
if split == "train":
    told = [plans.get(x["name"]) or [] for x in va.inputs]
    plans = [[w for w, *_ in q] for q in told]
    own = {}
else:
    own = np.load(f"outputs/caf_improve/pred/{c}_{opt.get('own', 'own_residual')}.npz")
I = [i for i in range(len(va.inputs)) if len(plans[i])]
if few < len(I):
    I = sorted(np.random.default_rng(0).choice(I, few, replace=False).tolist())
if split == "train":  # as long as in training: 40 - 400 frames
    I = [i for i in I if 40 <= len(va.targets[i]) <= 400]
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", "cuda")
frames = {i: len(own[str(i)]) if split == "val" else 4 * round(len(va.targets[i]) / 4) for i in I}


@torch.no_grad()
def borders(ids):
    out = {}
    for s in range(0, len(ids), 32):
        b = ids[s:s + 32]
        text, mask = g.tok.encode_batch([va.inputs[i]["text"] for i in b], device=g.dev)
        lg = torch.full((len(b),), CORPORA[g.corpus][1], device=g.dev)
        with torch.autocast("cuda", torch.bfloat16):
            P = g.book.batch([plans[i] for i in b], None, g.dev)
            R = g.net.read(text, mask, lg, P["sign"], P["pieces"], P["item"], who=torch.zeros_like(lg) if g.share else None)
        n = torch.tensor([round(frames[i] / 4) for i in b], device=g.dev)
        tm = torch.arange(int(n.max()), device=g.dev)[None] < n[:, None]
        a, e = layout(R["log_len"], P["item"], tm)
        for k, i in enumerate(b):
            m = len(plans[i])
            out[i] = (torch.stack((a[k, 1:m + 1], e[k, 1:m + 1]), 1) / n[k]).float().cpu().numpy()
    return out


B, t0, rng = borders(I) if split == "val" else {i: np.array([q[1:3] for q in told[i]], np.float32) for i in I}, time.time(), np.random.default_rng(1)
donor = {i: [int(j) for j in rng.permutation(I) if va.inputs[j]["text"] != va.inputs[i]["text"]][:8 * D] for i in I}
if split == "val":
    o, b, h, ids = load(c, "GT")
else:
    q = [np.asarray(va.targets[i], np.float32) for i in I]
    o, ids = np.cumsum([0] + [len(x) for x in q]), I
    b, h = joints(np.concatenate(q))
at = {int(i): u for u, i in enumerate(ids)}


@torch.no_grad()
def show(Z):
    out = []
    for s in range(0, len(Z), 64):
        q = Z[s:s + 64]
        y = torch.nn.utils.rnn.pad_sequence(q, batch_first=True).to(g.dev)
        n = torch.tensor([len(z) for z in q], device=g.dev)
        tm = torch.arange(y.shape[1], device=g.dev)[None] < n[:, None]
        with torch.autocast("cuda", torch.bfloat16):
            x = g.codec.decode(g.scale.inverse(y, tm), tm, g.fk).pose_133.float()
        out += [v[:4 * k].cpu().numpy() for v, k in zip(x, n.tolist())]
    return out


def cost(P):
    off = np.cumsum([0] + [len(p) for p in P])
    x, y = joints(np.concatenate(P))
    return body_hands(pairs(x, y, off, b, h, o, np.arange(len(I)), np.array([at[i] for i in I]))), np.linalg.norm(np.diff(x[:, [5, 6]], axis=0), axis=-1).mean()


base = None
for mode in modes:
    if mode in ("full", "text"):
        q = [dict(va.inputs[i], text=va.inputs[donor[i][0]]["text"]) if mode == "text" else va.inputs[i] for i in I]
        Z = g(q, [plans[i] for i in I], borders=[B[i] for i in I], frames=[frames[i] for i in I], latents=True)
    else:
        w = int(mode)
        req, plan, cut, n, who = [], [], [], [], []
        for i in I:
            p, m = plans[i], len(plans[i])
            for d in range(D):
                for k in range(m):
                    j = donor[i][(k + d) % len(donor[i])]
                    f = plans[j]
                    fill = [f[(u + k) % len(f)] for u in range(m)]
                    req.append(dict(va.inputs[i], text=va.inputs[j]["text"]))
                    plan.append([p[u] if abs(u - k) <= w else fill[u] for u in range(m)])
                    cut.append(B[i]); n.append(frames[i]); who.append((i, k))
        Y = g(req, plan, borders=cut, frames=n, latents=True, batch=64)
        got = {}
        for (i, k), y in zip(who, Y):
            got[i, k] = got.get((i, k), 0) + y / D
        Z = []
        for i in I:
            m, M = len(plans[i]), round(frames[i] / 4)
            mid = (np.arange(M) + 0.5) / M
            own_k = np.clip(np.searchsorted(B[i][:, 0], mid, side="right") - 1, 0, m - 1)  # rest before the first sign: with the first sign
            Z.append(torch.stack([got[i, int(k)][t] for t, k in enumerate(own_k)]))
    s, v = cost(show(Z))
    if base is None:
        base, v0 = s, v
        ref = cost([own[str(i)] for i in I])[0].mean(0) if own else (np.nan, np.nan)
        print(f"{c} {run} {split}: {len(I)} clips, stored {ref[0]:.3f} / {ref[1]:.3f}, donors {D}", flush=True)
    d = s - base
    e = 1.96 * d.std(0) / np.sqrt(len(d))
    print(f"   true context {mode:5s} Body {s[:, 0].mean():.3f} ({d[:, 0].mean():+.3f}+-{e[0]:.3f})  Hands {s[:, 1].mean():.3f} ({d[:, 1].mean():+.3f}+-{e[1]:.3f})  wrist speed {v / v0:.3f}  [{time.time() - t0:.0f} s]", flush=True)
