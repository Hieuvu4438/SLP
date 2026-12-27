"""Does the part of the network that writes the form of a sign from its name learn too little beside the language model? (CPU)

Only that part is trained on, from a checkpoint or from nothing, with the loss it has in training: the forms laid on the true time line
against the latents of the clip. Held-out loss on the clips that training watched; then the forms alone on the validation plans, on the
time lines of the network, scored like a system. Table: means of the uses weighted by max(z, 0)^2, on the same time lines.
usage: forms_first.py <corpus> <run> <evidence tag> <from: run | new> <steps> [lr=1e-3] [wide=1024] [ask=signed]"""

import copy
import json
import sys
import time

import kit
import numpy as np
import torch
from common import load, split
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.model import clarity
from methods.articulator_flow.plans import GAP, evidence_of_names
from methods.articulator_flow.prototypes import Uses, bridge
from methods.articulator_flow.train import hold_out

c, run, tag, start, steps, *more = sys.argv[1:]
o = dict(q.split("=") for q in more)
lr, ask, steps = float(o.get("lr", 1e-3)), o.get("ask", "signed"), int(steps)
torch.set_num_threads(int(o.get("threads", 8)))
g, va = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", "cpu"), split(c)
net, book = g.net.float(), g.book
tr = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plan = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
Z = json.load(open(f"outputs/caf_improve/plans/{c}_{tag}_evidence.json"))
own, sure = [plan["train"][n] for n in tr["names"]], [Z.get(n) for n in tr["names"]]
net.usual.copy_(evidence_of_names(book, own, sure)[0]), net.signed.copy_(evidence_of_names(book, own, sure)[1])
left = set(hold_out(tr["texts"], 256, np.random.default_rng(0)).tolist())
use = [i for i in range(len(own)) if own[i] and i not in left]
d = g.codec.latent_dims
part = torch.tensor([1.0] * d[0] + [1.5] * d[1] + [1.35] * d[2] + [1.35] * d[3])
part = part / part.mean()


class Writer(torch.nn.Module):
    def __init__(self, new):
        super().__init__()
        self.signs, self.form, self.told = (copy.deepcopy(q) for q in (net.signs, net.form, net.form_sure))
        if new:
            for q in (*self.form, *self.told):
                if hasattr(q, "reset_parameters"):
                    q.reset_parameters()
            for q in (self.signs.weight, self.form[-1].weight, self.form[-1].bias, self.told[-1].weight, self.told[-1].bias):
                torch.nn.init.zeros_(q)

    def forward(self, sign, pieces, z):
        w = (pieces >= 0).float()[..., None]
        x = (net.qwen.embed_tokens(pieces.clamp_min(0)).float() * w).sum(-2) / w.sum(-2).clamp_min(1) + self.signs(sign)
        return self.form(x + self.told(clarity(z))).unflatten(-1, (-1, net.latent_dim))


def batch(ids, hide, rng):
    P = book.batch([[w for w, *_ in own[i]] for i in ids], [np.array([z[1:] for z in own[i]]).reshape(-1, 2) for i in ids], "cpu")
    P["evidence"] = torch.full(P["sign"].shape, float("nan"))
    for b, i in enumerate(ids):
        if sure[i] and rng.random() >= hide:
            P["evidence"][b, 1 : len(own[i]) + 1] = torch.tensor([float("nan") if w == GAP else v for (w, *_), v in zip(own[i], sure[i], strict=True)])
    n = torch.tensor([len(tr["y"][i]) for i in ids])
    return P, pad_sequence([tr["y"][i].float() for i in ids], batch_first=True), torch.arange(int(n.max()))[None] < n[:, None], n


def error(write, ids, hide, rng):
    P, y, tm, n = batch(ids, hide, rng)
    cut = P["cut"] * n[:, None, None]
    src = net.source(bridge(write(P["sign"], P["pieces"], P["evidence"]), P["sign"], book.index.get(GAP)), cut[..., 0], cut[..., 1], P["item"], tm)
    return (((src - y).square() * part).mean(-1) * tm).sum() / tm.sum()


W, rng = Writer(start == "new"), np.random.default_rng(1)
gone = lambda: float(np.mean([error(W, q, 0.0, rng) for q in np.array_split(sorted(left, key=lambda i: len(tr["y"][i])), 8)]))  # noqa: E731
table = Uses(tr["y"], own, book, net.proto.shape[1] if net.proto is not None else 6, [e or [1.0] * len(q) for e, q in zip(sure, own, strict=True)]).mean()
opt = torch.optim.AdamW(W.parameters(), lr, betas=(0.9, 0.95), weight_decay=0.03)
ema = {k: v.detach().clone() for k, v in W.state_dict().items()}
order, t0, seen = np.array(sorted(use, key=lambda i: len(tr["y"][i]))), time.time(), []
with torch.no_grad():
    print(f"{c} {run}: {len(use)} clips, {len(left)} left out; loss on them: as in the network {gone():.4f}", flush=True) if start != "new" else None
    print(f"   table, not told {np.mean([float(error(lambda s, p, z: table[s], q, 0.0, rng)) for q in np.array_split(sorted(left), 8)]):.4f}", flush=True)
for k in range(1, steps + 1):
    for q in opt.param_groups:
        q["lr"] = lr * min(1, k / 150) * (0.05 + 0.475 * (1 + np.cos(np.pi * k / steps)))
    at = int(rng.integers(0, len(order) - 256))
    loss = error(W, rng.choice(order[at : at + 256], 64, replace=False).tolist(), 0.1, rng)
    opt.zero_grad(), loss.backward()
    torch.nn.utils.clip_grad_norm_(W.parameters(), 1.0)
    opt.step()
    seen.append(float(loss.detach()))
    with torch.no_grad():
        for n, v in W.state_dict().items():
            ema[n].lerp_(v, 1 - min(0.998, k / (k + 10)))
    if k % (steps // 6) == 0:
        mine = copy.deepcopy(W.state_dict())
        W.load_state_dict(ema)
        with torch.no_grad():
            print(f"   step {k}: training {np.mean(seen[-300:]):.4f}, left out {gone():.4f} ({time.time() - t0:.0f} s)", flush=True)
        W.load_state_dict(mine)
W.load_state_dict(ema)
plans, free, S = plan["val"], load(f"{c}_free"), kit.Scorer(c)
net.draft = lambda *q: (None, q[-1])
for name, write in ((f"forms_first_{run}_{start}{steps}", lambda s, p, z, *_: W(s, p, z)), (f"forms_first_{run}_table", lambda s, p, z, *_: table[s])):
    net.prototypes = write
    with torch.no_grad():
        x = g(va.inputs, plans, frames=[len(free[i]) for i in range(len(va.inputs))], sure=ask if ask[0].isalpha() else float(ask), bare=True)
    S(name, x)
    np.savez(f"outputs/caf_improve/pred/{c}_{name}.npz", **{str(i): v for i, v in enumerate(x)})
