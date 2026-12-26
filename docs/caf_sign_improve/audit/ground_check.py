"""Does the grounding read signs, or the signer and the topic? How2Sign, unseen real clips. (CPU, diagnosis)

A clip chooses its sentence among those of the same video (same signer, same topic), and among 256 of all videos.
Controls: the clip with its moments replaced by its mean pose; its frames in random order; the CTC word reader used so far.
usage: ground_check.py <tag> [output ...]      with outputs (names of parts.outputs): the same choice from generated motion
"""

import sys

import numpy as np
import torch
from ground import OUT, Ground, words_of
from kit import ROOT, fk_model, split
from parts import outputs
from recog import Reader, batched, collate

torch.set_num_threads(8)
va = split("how2sign", "val")
ft = [f.float() for f in torch.load(ROOT / "cache/how2sign_reader_feats_val.pt", map_location="cpu")]
said = [list(dict.fromkeys(q)) for q in words_of("how2sign", va)]
video = np.array([q["name"].split("/")[-1][:11] for q in (va.inputs[i] for i in range(len(va.inputs)))])
rng = np.random.default_rng(0)

st = torch.load(OUT / f"how2sign_{sys.argv[1]}.pt", map_location="cpu")
know = {w: k for k, w in enumerate(st["words"])}
net = Ground(st["state"]["vec"]).eval()
net.load_state_dict(st["state"])
rd = torch.load(ROOT / "cache/how2sign_wordreader.pt", weights_only=False, map_location="cpu")
old = Reader(81, len(rd["vocab"]), rd["width"]).eval()
old.load_state_dict(rd["state"])
index = {w: k for k, w in enumerate(rd["vocab"])}


@torch.no_grad()
def new_scores(fs):
    """[clips, all words]"""
    q, out = net.word(torch.arange(len(know))), []
    for s in range(0, len(fs), 32):
        h, m = net.motion(*collate(fs[s : s + 32]))
        out.append(net.score(q, h, m)[0].T)
    return torch.cat(out)


@torch.no_grad()
def old_scores(fs):
    out = []
    for s in range(0, len(fs), 32):
        lp, n = old(*collate(fs[s : s + 32]))
        out.append(torch.stack([p[:k].amax(0) for p, k in zip(lp, n.tolist())]))
    return torch.cat(out)


def ranks(S, ix, groups):
    S = S - S.mean(0, keepdim=True)  # how much more than other clips
    Y = torch.zeros(len(said), S.shape[1])
    for r, q in enumerate(said):
        Y[r, [ix[w] for w in q if w in ix]] = 1
    use, r, chance = Y.sum(1) > 0, [], []
    for g in groups:
        g = [i for i in g if use[i]]
        if len(g) < 5:
            continue
        P = S[g] @ (Y[g] / Y[g].sum(1, keepdim=True)).T  # clip, sentence
        r += ((P > P.diag()[:, None]).sum(1) + 1).tolist()
        chance += [float((1 / np.arange(1, len(g) + 1)).mean())] * len(g)
    r, c = 1 / np.array(r), np.array(chance)
    k = rng.integers(0, len(r), (2000, len(r)))
    lo, hi = np.percentile((r - c)[k].mean(1), [2.5, 97.5])
    return f"MRR {r.mean():.3f}, by chance {c.mean():.3f}, difference {(r - c).mean():+.3f} [{lo:+.3f}, {hi:+.3f}], first {100 * (r == 1).mean():.1f} %, {len(r)} clips"


same = [np.flatnonzero(video == v).tolist() for v in np.unique(video)]
o = rng.permutation(len(said))
any_ = [o[s : s + 256].tolist() for s in range(0, len(o) - 255, 256)]
inputs = {"real clips": ft, "only the mean pose": [f.mean(0, keepdim=True).expand_as(f) for f in ft], "frames in random order": [f[torch.randperm(len(f))] for f in ft]}
print(f"{len(same)} videos, {np.mean([len(g) for g in same]):.1f} clips each")
for name in sys.argv[2:]:
    z = outputs("how2sign", name, va)
    x = [f.float() for f in batched(fk_model("cpu"), [np.asarray(z[i], np.float32) for i in range(len(said))])]
    for label, S, ix in (("order-free", new_scores(x), know), ("CTC reader", old_scores(x), index)):
        print(f"  {name:28s} {label} | same video: {ranks(S, ix, same)}\n{'':42s}| all: {ranks(S, ix, any_)}", flush=True)
if sys.argv[2:]:
    sys.exit()
for label, x in inputs.items():
    S = new_scores(x)
    print(f"  order-free, {label:24s} same video: {ranks(S, know, same)}\n{'':40s}all: {ranks(S, know, any_)}", flush=True)
S = old_scores(ft)
print(f"  CTC reader, real clips{'':14s} same video: {ranks(S, index, same)}\n{'':40s}all: {ranks(S, index, any_)}")
