"""The prototypes alone as motion, without any network: how much do they say? (GPU for the decoder, validation, diagnosis)

Every item of the plan of a validation sentence gets its mean length in the training clips, scaled to the length of the real clip.
usage: proto_bare.py <corpus> <out name>=<plans file>[+<evidence file>] ...      writes outputs/caf_improve/pred/<corpus>_bare_<out name>.npz
With evidence every use counts with max(z, 0)^2 (weights of a sign have mean 1). Controls, after a second +: mixed = the weights of a sign
are dealt out again among its uses; single = one use of every sign, drawn at random, stands for it.
"""

import json
import sys

import numpy as np
import torch
from kit import DEV, split

from methods.articulator_flow.codec import KinemaCheremeCodec, LatentStandardizer
from methods.articulator_flow.geometry import KinemaSMPLX
from methods.articulator_flow.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from methods.articulator_flow.model import layout, owners
from methods.articulator_flow.plans import GAP, SignBook
from methods.articulator_flow.prototypes import Uses, bridge, lay_out
from methods.articulator_flow.train import ROOT

c = sys.argv[1]
train, va = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True), split(c)
store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
fk = KinemaSMPLX().to(DEV).eval()
codec = KinemaCheremeCodec(**store["codec_cfg"]).to(DEV).eval()
codec.load_state_dict(store["codec"])
scale = LatentStandardizer(dim=codec.latent_dim).to(DEV).eval()
scale.load_state_dict(store["standardizer"])
tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
frames = [len(y) for y in va.targets]
for arg in sys.argv[2:]:
    name, file = arg.split("=")
    file, *weigh = file.split("+")
    f = json.load(open(file))
    own = [f["train"][n] for n in train["names"]]
    book = SignBook.of([[g for g, *_ in q] for q in own], tok, 5)
    uses = Uses(train["y"], own, book, 6)
    if weigh:
        z, w = json.load(open(weigh[0])), []
        for n, y, q in zip(train["names"], train["y"], own):  # the same uses as in Uses
            B = book.batch([[g for g, *_ in q]], [np.array([v[1:] for v in q]).reshape(-1, 2)])
            cut = B["cut"][0] * len(y)
            e = torch.tensor([1.0, *(z.get(n) or [1.0] * len(q)), 1.0])
            w.append(e[(B["sign"][0] != 0) & (cut[:, 1] - cut[:, 0] >= 0.25)].clamp_min(0) ** 2 + 1e-3)
        w = torch.cat(w)
        how = weigh[1] if len(weigh) > 1 else ""
        if how:
            rng, s0 = torch.Generator().manual_seed(0), uses.sign
            a = torch.argsort(s0, stable=True)
            deal = torch.randperm(len(w), generator=rng)
            b = deal[torch.argsort(s0[deal], stable=True)]  # both sorted by sign; within a sign b is in random order
            w = torch.zeros_like(w).index_copy_(0, a, w[b])
            if how == "single":
                first = torch.ones_like(s0, dtype=torch.bool)
                first[1:] = s0[b][1:] != s0[b][:-1]
                w = torch.zeros_like(w).index_copy_(0, b, first.float())
        size = torch.zeros(len(book)).index_add_(0, uses.sign, w) ** 2 / torch.zeros(len(book)).index_add_(0, uses.sign, w**2).clamp_min(1e-9)
        many = uses.n[3:] > 0
        print(f"{name}: uses of a sign {np.percentile(uses.n[3:][many], [10, 50, 90])}, that count {np.percentile(size[3:][many], [10, 50, 90]).round(1)}", flush=True)
        w = w / (torch.zeros(len(book)).index_add_(0, uses.sign, w) / uses.n.clamp_min(1))[uses.sign]
        uses.sum = torch.zeros_like(uses.sum).index_add_(0, uses.sign, uses.use * w[:, None, None])
    proto = uses.mean().to(DEV)
    total, count = torch.zeros(len(book)), torch.zeros(len(book))
    for y, q in zip(train["y"], own):
        B = book.batch([[g for g, *_ in q]], [np.array([z[1:] for z in q]).reshape(-1, 2)])
        total.index_add_(0, B["sign"][0], ((B["cut"][0][:, 1] - B["cut"][0][:, 0]) * len(y)).clamp_min(0.25))
        count.index_add_(0, B["sign"][0], torch.ones(B["sign"].shape[1]))
    length = (total / count.clamp_min(1)).clamp_min(0.25).log().to(DEV)
    out = {}
    for s in range(0, len(frames), 64):
        ids = range(s, min(s + 64, len(frames)))
        n = torch.tensor([round(frames[i] / 4) for i in ids], device=DEV)
        tm = torch.arange(int(n.max()), device=DEV)[None] < n[:, None]
        P = book.batch([f["val"][i] for i in ids], device=DEV)
        a, e = layout(length[P["sign"]], P["item"], tm)
        src = lay_out(bridge(proto[P["sign"]], P["sign"], book.index.get(GAP)), owners(a, e, P["item"], tm)[0], a, e, tm)
        with torch.no_grad():
            x = codec.decode(scale.inverse(src, tm), tm, fk).pose_133.float().cpu().numpy()
        for i, q, k in zip(ids, x, n.tolist()):
            out[str(i)] = q[: 4 * k]
    np.savez(f"outputs/caf_improve/pred/{c}_bare_{name}.npz", **out)
    print(name, len(out), "clips; mean tokens of a sign", round(float((total[3:] / count[3:].clamp_min(1)).mean()), 2), flush=True)
