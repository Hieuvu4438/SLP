"""What a crowd of networks agrees on for sentences that nobody has signed (one GPU process, no reference, no validation clip).

All members draw the same sentence on the time line of the first one. At every step of the flow each says the clean motion it expects; what changes slower than
1 Hz becomes the mean of all, and each goes on with its own faster part (together.py, sloop). The latents of the first member are the label: the slow part is the
crowd's, the fast part is one signer's, not a mean.
usage: crowd_label.py <corpus> <sentences.json> <out.pt> <A> [<B>,<C>...] [check=1] [first=<n>] [plans=<json>]    names of outputs/caf_improve/ckpt/<corpus>, or v23
  check=1: the sentences are those of the validation split; the outputs are scored, to see that this file does what together.py does
  plans: list of plans, one per sentence (needed for csl); else the content words of the sentence, as for the reported method
"""
import json
import sys
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.infer import CORPORA, Generator
from methods.articulator_flow.language import STAGGERED_SCHEDULE_6, sample_smooth_gp_noise, stable_seed, token_scale_ids
from methods.articulator_flow.model import SignAnchorFlow, layout
from methods.articulator_flow.plans import GAP
from methods.articulator_flow.prototypes import bridge
from slp.planning.words import content_spans

c, source, target, A = sys.argv[1:5]
rest = sys.argv[5:]
others = [q for q in rest if "=" not in q]
others = others[0].split(",") if others else []
opt = dict(a.split("=") for a in rest if "=" in a)
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(min(1.0, float(opt.get("memory", 14)) * 1e9 / torch.cuda.get_device_properties(0).total_memory))
STRETCH = dict(phoenix=1.0, csl=1.092, how2sign=1.058)[c]  # of the reported method


def network(n):
    if n != "v23":
        return Generator(f"outputs/caf_improve/ckpt/{c}/{n}.pt", dev)
    g = Generator(f"outputs/caf_improve/ckpt/{c}/{'plain' if c != 'csl' else 'residual'}.pt", dev)  # V23 = the plain network with the weights of the released bundle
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


if opt.get("check"):
    import kit
    va = kit.split(c)
    texts, names = [r["text"] for r in va.inputs], [r["name"] for r in va.inputs]
else:
    texts = json.load(open(source))[: int(opt.get("first", 10**9))]
    names = texts
if "plans" in opt:
    plans = json.load(open(opt["plans"]))[: len(texts)]
else:
    if c == "csl":
        raise SystemExit("csl needs the plans of the planner: plans=<json>")
    plans = [[w for w, *_ in content_spans(t, dict(phoenix="de_DE", how2sign="en_XX")[c])] for t in texts]
if opt.get("check"):
    stored = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    print("plans equal to the stored ones:", sum(a == b for a, b in zip(plans, stored)), "of", len(stored), flush=True)
G = {n: network(n) for n in [A, *others]}
g0, lang = G[A], CORPORA[c][1]
g0.book.batch(plans[:4], None, dev)


@torch.no_grad()
def read(g, P, T, lg):
    return g.net.read(*T, lg, P["sign"], P["pieces"], P["item"])


@torch.no_grad()
def draw(ids):
    T = g0.tok.encode_batch([texts[i] for i in ids], device=dev)
    lg = torch.full((len(ids),), lang, device=dev)
    with torch.autocast("cuda", torch.bfloat16):
        P = g0.book.batch([plans[i] for i in ids], None, dev)
        R0 = read(g0, P, T, lg)
        n = (STRETCH * R0["units"].float()).round().long().clamp(10, 100)
        tm = torch.arange(int(n.max()), device=dev)[None] < n[:, None]
        w = tm.float()[..., None]
        cut = torch.stack(layout(R0["log_len"], P["item"], tm), -1) / n[:, None, None]
        z = [sample_smooth_gp_noise((1, k, g0.net.latent_dim), device=dev, ell=g0.net.gp_ell, generator=torch.Generator(dev).manual_seed(stable_seed(f"{c}:{names[i]}")))[0] for i, k in zip(ids, n.tolist())]
        z, K = pad_sequence(z, batch_first=True), {}
        for q, g in G.items():
            anchor = src = None
            if g.planned:
                P = g.book.batch([plans[i] for i in ids], None, dev)
                R = R0 if g is g0 else read(g, P, T, lg)
                a, e = layout(R["log_len"], P["item"], tm)
                anchor = g.net.anchors(R["state"], a, e, P["item"], tm, None)
                proto = g.net.prototypes(P["sign"], P["pieces"], None, lg, a, e, P["item"])
                src = None if proto is None else g.net.source(bridge(proto, P["sign"], g.book.index.get(GAP)), a, e, P["item"], tm)
            K[q] = anchor, src if g.residual else None, ((z if src is None else src + g.spread * z).float() * w)
        clock = torch.tensor(STAGGERED_SCHEDULE_6, device=dev)[:, token_scale_ids(tm.shape[1], dev).expand(len(tm), -1)]
        Y, body = {q: K[q][2] for q in G}, {q: None for q in G}
        for k in range(len(clock) - 1):
            t, u = clock[k], clock[k + 1]
            X = {q: g.net.flow(*T, lg, Y[q], t, tm, K[q][0], body[q], None, None, K[q][1]).float() for q, g in G.items()}
            if len(X) > 1:
                m = sum(X.values()) / len(X)
                X = {q: v + slower(m - v, tm) for q, v in X.items()}
            if k < len(clock) - 2:
                body = {q: g0.feel(X[q], tm) for q in G}
                Y = {q: (v + (u - t)[..., None] * (X[q] - v) / (1 - t).clamp_min(1e-4)[..., None]) * w for q, v in Y.items()}
    return X[A] * w, n, tm, cut, P["item"]


order = np.argsort([len(t) for t in texts])
out, t0 = [None] * len(texts), time.time()
for s in range(0, len(order), 48):
    ids = order[s : s + 48].tolist()
    y, n, tm, cut, item = draw(ids)
    if opt.get("check"):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            pose = g0.codec.decode(g0.scale.inverse(y, tm), tm, g0.fk).pose_133.float().cpu().numpy()
    for u, i in enumerate(ids):
        k, m = int(n[u]), int(item[u].sum())
        out[i] = (y[u, :k].half().cpu(), [[g, *map(float, q)] for g, q in zip(plans[i], cut[u, 1 : m - 1].tolist())])
        if opt.get("check"):
            out[i] += (pose[u, : 4 * k].copy(),)
    if s // 48 % 20 == 0:
        print(f"{s + len(ids)} of {len(order)}  {time.time() - t0:.0f} s  {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
if opt.get("check"):
    from gpu_points import joints
    from fast import body_hands, pairs
    from kin import load
    o, b, h, ids = load(c, "GT")
    at = {int(i): u for u, i in enumerate(ids)}
    X = [q[2] for q in out]
    off = np.cumsum([0] + [len(p) for p in X])
    s = body_hands(pairs(*joints(np.concatenate(X)), off, b, h, o, np.arange(len(X)), np.array([at[i] for i in range(len(X))])))
    print(f"{c} {A} {others}: Body {s[:, 0].mean():.3f} Hands {s[:, 1].mean():.3f}  length {off[-1] / (o[1:] - o[:-1]).sum():.3f}", flush=True)
    np.savez(target.replace(".pt", ".npz"), **{str(i): p for i, p in enumerate(X)})
else:
    torch.save(dict(corpus=c, crowd=[A, *others], texts=texts, y=[q[0] for q in out], plans=[q[1] for q in out]), target)
print(f"finished {time.time() - t0:.0f} s")
