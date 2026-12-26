"""Should the network know which planned signs are doubtful? Tests at inference with finished networks, no training. (GPU, CSL validation)

The planner gives every sign a probability p. A doubtful sign can be shown to the network as a rare one (no prototype, no entry of
its own, only the meaning of its word), dropped, or its prototype made weaker; the network that knows evidence (`told`) can be
asked for as much evidence as signs with this p have in training sentences that the planner had not seen.
usage: trust.py <run> <mode> ...     modes: own | true (ORACLE: signs that are not in the gloss count as rare; ceiling only) |
  rare<p> | drop<p> | weak | z<more> (needs a network that knows evidence)
first=<n>: only so many clips, nothing is scored or stored (smoke test)"""

import json
import sys
from collections import Counter

import kit
import numpy as np
import torch
from common import load, split

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.plans import END, RARE, START

few = next((int(a[6:]) for a in sys.argv if a.startswith("first=")), 0)
c, run, modes = "csl", sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("first=")]
RUN = "outputs/runs/prr_final_csl/plan_render_refine/seed0_20261224-200108-094816"
rec, val = json.load(open(f"{RUN}/plans.json")), json.load(open(f"outputs/caf_improve/plans/{c}.json"))
true = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
assert [r["signs"] for r in rec] == val["val"]


class Sign(str):
    """a name that remembers how far it can be trusted"""

    def __new__(cls, name, p, ok):
        s = super().__new__(cls, name)
        s.p, s.ok = p, ok
        return s


plans = []
for r, t in zip(rec, true):
    left, q = Counter(t), []
    for g, p in zip(r["signs"], r["p"]):
        ok = left[g] > 0
        left[g] -= ok
        q.append(Sign(g, p, ok))
    plans.append(q)

# evidence that signs with this p have: the plan of a planner that did not see the sentence, against the clip
z_of, seen = json.load(open(f"outputs/caf_improve/plans/{c}_tilex_evidence.json")), json.load(open(f"{RUN}/train_plans.json"))
names = torch.load("outputs/chereme_anchor_flow/v20/cache_caget/csl/train.pt", map_location="cpu", weights_only=True)
P, Z = [], []
for n, t in zip(names["names"], names["texts"]):
    if t in seen and n in z_of:
        have = {}
        for (g, *_), z in zip(val["train"][n], z_of[n]):
            have.setdefault(g, []).append(z)
        for g, p in zip(*seen[t]):
            P.append(p)
            Z.append(have[g].pop(0) if have.get(g) else 0.0)
P, Z = np.array(P), np.array(Z)
edge = np.quantile(P, np.linspace(0, 1, 11))
mid = np.array([P[(P >= a) & (P <= b)].mean() for a, b in zip(edge, edge[1:])])
usual = np.array([Z[(P >= a) & (P <= b)].mean() for a, b in zip(edge, edge[1:])])
print("evidence by probability of the planner:", " ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(mid, usual)), flush=True)
right = lambda p: float(np.interp(p, [0.1, 0.3, 0.5, 0.7, 0.9], [0.33, 0.54, 0.65, 0.75, 0.82])) / 0.82  # share that is right on validation; only for `weak`, a probe

va, free, S = split(c), load(f"{c}_free"), None if few else kit.Scorer(c)
inputs, plans = va.inputs[: few or None], plans[: few or None]
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", kit.DEV)
batch, source, anchors = g.book.batch, g.net.source, g.net.anchors
mode, now = "own", {}


def batched(q, borders=None, device="cpu"):
    out = batch(q, borders, device)
    k = out["sign"].shape[1]
    row = lambda f, fill: torch.tensor([[fill] + [f(s) for s in r] + [fill] * (k - 1 - len(r)) for r in q], device=device)
    if mode == "true" or mode.startswith("rare"):
        bad = row(lambda s: not s.ok if mode == "true" else s.p < float(mode[4:]), False)
        out["sign"] = out["sign"].masked_fill(bad, RARE)
        now["share"] = now.get("share", 0) + int(bad.sum())
    if mode == "weak":
        now["w"] = row(lambda s: right(s.p), 1.0)
    if mode.startswith("z"):
        now["z"] = row(lambda s: float(np.interp(s.p, mid, usual)), float("nan")) + float(mode[1:] or 0)
    return out


def sourced(proto, *a):
    return source(proto * now["w"][..., None, None].to(proto) if mode == "weak" else proto, *a)


def anchored(state, a, e, item, tm, z=None):
    if z is not None and mode.startswith("z") and float(torch.nan_to_num(z, nan=7.0).min()) == 7.0:  # the call that asks for the arms
        z = torch.where(torch.isfinite(z), now["z"].to(z), z)
    return anchors(state, a, e, item, tm, z) if z is not None else anchors(state, a, e, item, tm)


g.book.batch, g.net.source, g.net.anchors = batched, sourced, anchored
knows, first = getattr(g.net, "sure", None) is not None, None
frames = [len(free[i]) for i in range(len(inputs))]
for mode in modes:
    now = {}
    q = [[s for s in r if s.p >= float(mode[4:])] or r[:1] for r in plans] if mode.startswith("drop") else plans
    ask = dict(sure=7.0 if mode.startswith("z") else 2.0, calm=True) if knows else {}
    p = g(inputs, q, frames=frames, **ask)
    if few:
        first = first or p
        print(mode, [x.shape for x in p], "mean change of the pose against the first mode", [round(float(np.abs(x - y).mean()), 4) for x, y in zip(p, first)], {k: v if isinstance(v, int) else tuple(v.shape) for k, v in now.items()}, flush=True)
        continue
    np.savez(f"outputs/caf_improve/pred/{c}_trust_{run}_{mode}.npz", **{str(i): x for i, x in enumerate(p)})
    S(f"trust_{run}_{mode}", p)
    np.savez(f"outputs/caf_improve/pred/{c}_trust_{run}_{mode}_clips.npz", n=S.n, **S.last)
    first = first or S.last
    i = np.random.default_rng(0).integers(len(p), size=(4000, len(p)))
    o = []
    for k in S.last:
        d = np.asarray(S.last[k], float) - np.asarray(first[k], float)
        b = d[i].mean(1) if k in ("body", "hand") else 100 * d[i].sum(1) / S.n[i].sum(1)
        o.append(f"{k} {d.mean() if k in ('body', 'hand') else 100 * d.sum() / S.n.sum():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
    print(f"   {mode} against {modes[0]}:", "; ".join(o), f"| signs shown as rare: {now.get('share', 0)}", flush=True)
