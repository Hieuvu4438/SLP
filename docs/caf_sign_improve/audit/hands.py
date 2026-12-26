"""Hand shape as a decision on top of a finished network (GPU; the network stays as it is).

A code book of 64 hand shapes per hand is made from the hand streams of the training latents. A small head reads what the transformer
holds at t = 0 and says, for every token and hand, which shape it is. At inference the hand of the network is drawn towards that shape.
usage: hands.py <corpus> <run> [k=64] [sure=2] [plans=<core>]
  -> outputs/caf_improve/pred/<corpus>_anchor_<run>_hands<pull>.npz for a pull of 0, 0.5, 0.7, 1, and <...>_handsnear (0.7 towards the
     centre nearest to the network's own hand: sharper, but nothing decided anew)
"""

import json
import sys

import kit
import numpy as np
import torch
import torch.nn.functional as F
from common import load, split
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.model import layout
from methods.articulator_flow.prototypes import Uses
from methods.articulator_flow.language import sample_smooth_gp_noise, stable_seed
from methods.articulator_flow.train import CORPORA, ROOT

c, run = sys.argv[1:3]
opt = dict(a.split("=") for a in sys.argv[3:])
K, dev = int(opt.get("k", 64)), "cuda"
torch.manual_seed(0)
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt")
net, lang = g.net, CORPORA[c][1]
assert g.residual and net.sure is None and not g.sign_levels, "only for networks without evidence so far"
d = g.codec.latent_dims
HAND = [slice(d[0] + d[1], d[0] + d[1] + d[2]), slice(d[0] + d[1] + d[2], sum(d))]  # left, right
train = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
own = [f["train"][n] for n in train["names"]]
uses = Uses(train["y"], own, g.book, net.proto.shape[1])

# --- code book
Y = torch.cat([y.float() for y in train["y"]]).to(dev)
book = []
for s in HAND:
    z = Y[torch.randperm(len(Y), device=dev)[:200_000], s]
    m = z[torch.randperm(len(z), device=dev)[:K]]
    for _ in range(40):
        a = torch.cdist(z, m).argmin(1)
        n = torch.bincount(a, minlength=K)
        m = torch.where(n[:, None] > 0, torch.zeros_like(m).index_add_(0, a, z) / n.clamp_min(1)[:, None], z[torch.randint(len(z), (K,), device=dev)])
    book.append(m)
book = torch.stack(book)  # [2,K,32]


def classes(y):
    return torch.stack([torch.cdist(y[..., s].flatten(0, -2), book[k]).argmin(-1).view(y.shape[:-1]) for k, s in enumerate(HAND)], -1)


share = 1 - sum((Y[:, s] - book[k][torch.cdist(Y[:, s], book[k]).argmin(1)]).square().sum() for k, s in enumerate(HAND)) / sum((Y[:, s] - Y[:, s].mean(0)).square().sum() for s in HAND)
print(f"{K} shapes explain {share:.2f} of the variance of the hand streams", flush=True)


# --- what the network holds at t = 0, on the true time line of the training clips
def look(text, mask, tm, anchor, src, noise):
    """state and estimate of one pass at t = 0"""
    lg, zero = torch.full((len(tm),), lang, device=dev), torch.zeros(tm.shape, device=dev)
    h, x1 = net.flow(text, mask, lg, src + g.spread * noise, zero, tm, anchor, None, None, None, src, state=True)
    return torch.cat([h, x1, src], -1)


X, T, who = [], [], []
order = sorted(range(len(own)), key=lambda i: len(train["y"][i]))
with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
    for b in range(0, len(order), 48):
        ids = order[b : b + 48]
        y = pad_sequence([train["y"][i].float() for i in ids], batch_first=True).to(dev)
        n = torch.tensor([len(train["y"][i]) for i in ids], device=dev)
        tm = torch.arange(y.shape[1], device=dev)[None] < n[:, None]
        text, mask = g.tok.encode_batch([train["texts"][i] for i in ids], device=dev)
        P = g.book.batch([[q for q, *_ in own[i]] for i in ids], [np.array([v[1:] for v in own[i]]).reshape(-1, 2) for i in ids], dev)
        R = net.read(text, mask, torch.full((len(ids),), lang, device=dev), P["sign"], P["pieces"], P["item"])
        a, e = (P["cut"] * n[:, None, None]).unbind(-1)
        src = net.source(uses.without(ids, P["sign"]).to(dev), a, e, P["item"], tm)
        q = look(text, mask, tm, net.anchors(R["state"], a, e, P["item"], tm), src, sample_smooth_gp_noise(y.shape, device=dev, ell=net.gp_ell))
        X.append(q[tm].half().cpu())
        T.append(classes(y)[tm].cpu())
        who.append(torch.tensor(ids).repeat_interleave(n.cpu()))
X, T, who = torch.cat(X), torch.cat(T), torch.cat(who)
late = torch.rand(len(own), generator=torch.Generator().manual_seed(1))[who] < 0.05  # clips the head does not learn from (the network did)
print(f"{len(X)} tokens, {X.shape[1]} numbers each", flush=True)
head = torch.nn.Sequential(torch.nn.LayerNorm(X.shape[1]), torch.nn.Linear(X.shape[1], 512), torch.nn.SiLU(), torch.nn.Dropout(0.3), torch.nn.Linear(512, 2 * K)).to(dev)
o = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=0.05)
ix, steps = (~late).nonzero()[:, 0], 6000
for k in range(steps):
    for p in o.param_groups:
        p["lr"] = 5e-4 * min(1, k / 200) * (0.5 + 0.5 * np.cos(np.pi * k / steps))
    b = ix[torch.randint(len(ix), (2048,))]
    L = F.cross_entropy(head(X[b].float().to(dev)).view(-1, K), T[b].to(dev).view(-1))
    o.zero_grad()
    L.backward()
    o.step()
    if (k + 1) % 1500 == 0:
        head.eval()
        with torch.no_grad():
            r = torch.cat([head(q.float().to(dev)).view(-1, 2, K).argmax(-1).cpu() for q in X[late].split(8192)])
            near = classes(X[late][:, 1024 : 1024 + 128].float().to(dev)).cpu()
        print(f"step {k + 1} loss {L.item():.3f}; right class on clips left out, left and right hand: head {(r == T[late]).float().mean(0).tolist()}, nearest to the estimate {(near == T[late]).float().mean(0).tolist()}", flush=True)
        head.train()
head.eval()

# --- validation
va, free = split(c), load(f"{c}_free")
out, chosen = {k: {} for k in ("0", "0.5", "0.7", "1", "near")}, []
with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
    for b in range(0, len(va.inputs), 32):
        ids = list(range(b, min(b + 32, len(va.inputs))))
        text, mask = g.tok.encode_batch([va.inputs[i]["text"] for i in ids], device=dev)
        lg, P = torch.full((len(ids),), lang, device=dev), g.book.batch([f["val"][i] for i in ids], None, dev)
        R = net.read(text, mask, lg, P["sign"], P["pieces"], P["item"])
        n = torch.tensor([round(len(free[i]) / 4) for i in ids], device=dev)
        tm = torch.arange(int(n.max()), device=dev)[None] < n[:, None]
        a, e = layout(R["log_len"], P["item"], tm)
        anchor, src = net.anchors(R["state"], a, e, P["item"], tm), net.source(net.proto[P["sign"]], a, e, P["item"], tm)
        z = pad_sequence([sample_smooth_gp_noise((1, k, net.latent_dim), device=dev, ell=net.gp_ell, generator=torch.Generator(dev).manual_seed(stable_seed(f"{c}:{va.inputs[i]['name']}")))[0] for i, k in zip(ids, n.tolist())], batch_first=True)
        y = net.rollout(text, mask, lg, tm, src + g.spread * z, anchor, g.feel, None, base=src).float()
        k = head(look(text, mask, tm, anchor, src, z).float()).view(*tm.shape, 2, K).argmax(-1)
        chosen.append((k == classes(y))[tm].float().cpu())
        for name, res in out.items():
            x = y.clone()
            for s, h in enumerate(HAND):
                pull = 0.7 if name == "near" else float(name)
                x[..., h] = torch.lerp(y[..., h], book[s][classes(y)[..., s] if name == "near" else k[..., s]], pull)
            q = g.codec.decode(g.scale.inverse(x, tm), tm, g.fk).pose_133.float().cpu().numpy()
            for i, w, m in zip(ids, q, n.tolist()):
                res[i] = w[: 4 * m].copy()
print("the head keeps the shape nearest to the network's own hand in", torch.cat(chosen).mean(0).tolist(), flush=True)
S = kit.Scorer(c)
for name, res in out.items():
    tag = f"anchor_{run}_hands{name}"
    p = [res[i] for i in range(len(res))]
    np.savez(f"outputs/caf_improve/pred/{c}_{tag}.npz", **{str(i): x for i, x in enumerate(p)})
    S(tag, p)
    np.savez(f"outputs/caf_improve/pred/{c}_{tag}_clips.npz", n=S.n, **S.last)
