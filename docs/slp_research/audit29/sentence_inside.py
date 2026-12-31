"""Has a network lost the sentence, or does it only not look at it? (CPU, validation, no training of the networks)
The states of the transformer are averaged over the words, or over the motion tokens, and a ridge regression learned on training sentences tells
which signs the clip has. Two conditions, because Residual never runs on a sentence alone while V23 does:
  alone    [sentence]                                      how AGY measured it (probe 5B, 5C)
  inside   [sentence | motion], first step of the flow     how the network works; the plan is that of ANOTHER sentence, so it tells nothing
  hidden   the same, no plan at all                        for networks that have learned it, and V23
Score: mean average precision over the signs that at least 5 validation clips have. Validation sentences do not occur in training.
A network without prototypes (`anchor`) starts from noise, as it does in use.
usage: sentence_inside.py <corpus> <name=checkpoint> ... [threads=<n>]     name `v23` = a state of V23"""
import json
import sys

import kit
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score

from methods.hidden_plan_flow.data import CORPORA
from methods.hidden_plan_flow.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter, sample_smooth_gp_noise
from methods.hidden_plan_flow.model import HiddenPlanNetwork, layout
from methods.hidden_plan_flow.plans import SignBook

c = sys.argv[1]
opt = dict(q.split("=", 1) for q in sys.argv[2:])
torch.set_num_threads(int(opt.pop("threads", 8)))
LAYERS, LONG, TRAIN = (8, 16, 24, 28), 28, 1200
tr, va = kit.split(c, "train").inputs, kit.split(c).inputs
f = json.load(open(f"outputs/sign_residual_flow/plans/{c}.json"))
oracle = f"outputs/caf_improve/plans/{c}_oracle.json"
rng = np.random.default_rng(0)
once = {}
for x in tr:
    if x["name"] in f["train"]:
        once.setdefault(x["text"], [g for g, *_ in f["train"][x["name"]]])
pick = [list(once)[k] for k in rng.permutation(len(once))[:TRAIN]]
true = json.load(open(oracle))["val"] if c == "csl" else f["val"]
new = {x["text"]: q for x, q in zip(va, true) if x["text"] not in once}
texts, sets = pick + list(new), [set(once[t]) for t in pick] + [set(q) for q in new.values()]
n = len(pick)
seen = [g for g in {g for s in sets[n:] for g in s} if sum(g in s for s in sets[n:]) >= 5 and sum(g in s for s in sets[:n]) >= 5]
Y = np.array([[g in s for g in seen] for s in sets], np.float32)
plans = [once[pick[k]] for k in rng.permutation(n)] + [once[pick[k]] for k in rng.integers(0, n, len(new))]
print(f"{c}: {n} training sentences, {len(new)} validation sentences, {len(seen)} signs", flush=True)
tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)


def score(h):
    m, s = h[:n].mean(0), h[:n].std(0) + 1e-5
    h = (h - m) / s
    p = RidgeCV(alphas=np.logspace(2, 5, 7)).fit(h[:n], Y[:n]).predict(h[n:])
    return np.mean([average_precision_score(Y[n:, j], p[:, j]) for j in range(len(seen))])


for who, path in opt.items():
    s = torch.load(path, map_location="cpu", weights_only=who != "v23", mmap=True)
    first = who == "v23"
    names = [] if first else s["names"]
    book = SignBook(names, tok)
    net = HiddenPlanNetwork(len(book), phases=6 if first else s.get("phases", 6)).eval()
    if first:
        net.load_v23({k: v.float() for k, v in s["llm"].items()})
    else:
        net.load_state_dict(s["net"], strict=False)
    keep = []
    net.qwen.register_forward_pre_hook(lambda m, a, k: (a, k | dict(output_hidden_states=True)), with_kwargs=True)
    net.qwen.register_forward_hook(lambda m, a, k, o: keep.append(o.hidden_states), with_kwargs=True)
    H = {}

    def store(case, part, states, mask):
        w = mask.float()[..., None]
        for q in LAYERS:
            H.setdefault((case, part, q), []).append(((states[q].float() * w).sum(1) / w.sum(1).clamp_min(1)).numpy())

    with torch.no_grad():
        for k in range(0, len(texts), 32):
            text, mask = tok.encode_batch(texts[k:k + 32], device="cpu")
            b, t = text.shape
            lang, tm = torch.full((b,), CORPORA[c][1]), torch.ones(b, LONG, dtype=torch.bool)
            z = sample_smooth_gp_noise((b, LONG, net.latent_dim), device="cpu", ell=net.gp_ell, generator=torch.Generator().manual_seed(k))
            keep.clear()
            net._qwen(net.qwen.embed_tokens(text).float(), mask.bool())
            store("alone", "words", keep[-1], mask)
            cases = ["hidden"]
            if not first:
                P = book.batch(plans[k:k + 32], None, "cpu")
                R = net.read(text, mask, lang, P["sign"], P["pieces"], P["item"])
                a, e = layout(R["log_len"], P["item"], tm)
                anchor, src = net.anchors(R["state"], a, e, P["item"], tm), net.source(net.proto[P["sign"]], a, e, P["item"], tm)
                cases.append("inside")
            for case in cases:
                none = torch.zeros_like(tm)
                blank = torch.zeros(b, LONG, net.dim)
                keep.clear()
                if case == "hidden":
                    net.estimate(text, mask, lang, z, torch.zeros(b, LONG), tm, blank, torch.zeros_like(z), None if first else none, none)
                else:
                    net.estimate(text, mask, lang, src + 0.3 * z if "phases" in s else z, torch.zeros(b, LONG), tm, anchor, src)
                store(case, "words", [q[:, :t] for q in keep[-1]], mask)
                store(case, "motion", [q[:, -LONG:] for q in keep[-1]], tm)
    for case, part in dict.fromkeys((a, b) for a, b, _ in H):
        print(f"{who:10s} {case:7s} {part:7s}" + "".join(f"  L{q:02d} {score(np.concatenate(H[case, part, q])):.3f}" for q in LAYERS), flush=True)
    del net, s
print("chance", round(float(Y[n:].mean()), 3))
print("finished")
