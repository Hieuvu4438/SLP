"""A plan as a belief: every place of the plan holds the planner's distribution over signs, not only its best guess. (GPU, CSL validation, no training)

Names that were found without glosses are redundant (two names for one sign), so the best name has 0.54 on average while its
synonyms hold much of the rest. The base of the flow then is the mean of the prototypes under the belief, and so is the name.
usage: soft.py <run> <mode> ...    modes: own | proto (prototypes only) | both (prototypes and names) | proto2, both2 (belief squared: sharper)
first=<n>: smoke test. The beliefs of the five planners are stored once in outputs/caf_improve/plans/csl_belief.json"""

import json
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from common import load, split

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.plans import RARE
from methods.plan_render_refine.planner import BOS, EOS, LANGUAGE, Planner

few = next((int(a[6:]) for a in sys.argv if a.startswith("first=")), 0)
c, run, modes = "csl", sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("first=")]
RUN = Path("outputs/runs/prr_final_csl/plan_render_refine/seed0_20261224-200108-094816")
MOST, UNNAMED = 8, "<rare>"  # the planners' symbol for a word without a name; the plan holds the word itself
rec = json.load(open(RUN / "plans.json"))
store = Path(f"outputs/caf_improve/plans/{c}_belief.json")


@torch.no_grad()
def beliefs():
    """the five planners read the plan that they wrote together; at every place: their mean probability of every sign"""
    signs = torch.load(RUN / "checkpoints/model.pt", map_location="cpu", weights_only=False)["planner_signs"]
    todo = {r["text"]: r["signs"] for r in rec}
    texts = sorted(todo, key=len)
    total = {}
    for f in sorted((RUN / "checkpoints").glob("planner*.pt")):
        net = Planner("facebook/mbart-large-cc25", LANGUAGE[c], signs)
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        net = net.to(kit.DEV).float().eval()
        for s in range(0, len(texts), 48):
            b = texts[s : s + 48]
            y = torch.full((len(b), max(len(todo[t]) for t in b) + 1), EOS)
            for i, t in enumerate(b):
                y[i, : len(todo[t]) + 1] = torch.tensor([BOS, *(net.index.get(g, net.index[UNNAMED]) for g in todo[t])])
            p = net.step(y.to(kit.DEV), None, *net.encode(b)).float().softmax(-1).cpu()
            for i, t in enumerate(b):
                total[t] = total.get(t, 0) + p[i, : len(todo[t])] / 5
        del net
        print("read", f.name, flush=True)
    out = {}
    for t, p in total.items():
        p[:, [BOS, EOS]] = 0
        for j, g in enumerate(todo[t]):
            if g in signs:
                p[j, 2 + signs.index(UNNAMED)] = 0
        v, i = p.topk(MOST)
        out[t] = [[[g if signs[int(k) - 2] == UNNAMED else signs[int(k) - 2], round(float(q), 4)] for k, q in zip(a, b)] for g, a, b in zip(todo[t], i, v)]
    return out


if not store.exists():
    b = beliefs()
    store.write_text(json.dumps(b, ensure_ascii=False))
belief = json.loads(store.read_text())
own = [dict(zip(r["signs"], r["p"])) for r in rec]
best = [[q[0][0] == g for q, g in zip(belief[r["text"]], r["signs"])] for r in rec]
print(f"the planned sign is the most likely one at {100 * np.mean([v for b in best for v in b]):.1f} % of the places; "
      f"mean belief of the first 1, 2, 4, 8 names: " + " ".join(f"{np.mean([sum(p for _, p in q[:k]) for r in rec for q in belief[r['text']]]):.2f}" for k in (1, 2, 4, 8)), flush=True)
for r in rec[:3]:
    print("  ", r["text"], [[(g, p) for g, p in q[:4]] for q in belief[r["text"]]], flush=True)

va, free, S = split(c), load(f"{c}_free"), None if few else kit.Scorer(c)
inputs, plans = va.inputs[: few or None], [r["signs"] for r in rec][: few or None]
of = {id(q): belief[r["text"]] for q, r in zip(plans, rec)}
g = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", kit.DEV)
batch, source, names = g.book.batch, g.net.source, g.net.names
mode, now = "own", {}


def batched(q, borders=None, device="cpu"):
    out = batch(q, borders, device)
    if mode == "own":
        return out
    b, k = out["sign"].shape
    who, p = out["sign"][..., None].repeat(1, 1, MOST), torch.zeros(b, k, MOST, device=device)
    piece = out["pieces"][:, :, None].repeat(1, 1, MOST, 1)
    p[..., 0] = 1
    for i, r in enumerate(q):
        for j, cand in enumerate(of[id(r)]):
            w = np.array([v for _, v in cand]) ** (2 if mode.endswith("2") else 1)
            p[i, j + 1] = torch.tensor(w / w.sum(), dtype=torch.float32, device=device)
            for m, (name, _) in enumerate(cand):
                x = g.book.pieces(name)
                who[i, j + 1, m] = g.book.index.get(name, RARE)
                piece[i, j + 1, m] = -1
                piece[i, j + 1, m, : len(x)] = torch.tensor(x, device=device)
    now.update(who=who, p=p, piece=piece)
    return out


def sourced(proto, *a):
    return source(proto if mode == "own" else (g.net.proto[now["who"]] * now["p"][..., None, None]).sum(2).to(proto), *a)


def named(sign, pieces):
    return (names(now["who"], now["piece"]) * now["p"][..., None]).sum(2) if mode.startswith("both") else names(sign, pieces)


g.book.batch, g.net.source, g.net.names = batched, sourced, named
frames, first = [len(free[i]) for i in range(len(inputs))], None
for mode in modes:
    p = g(inputs, plans, frames=frames, **(dict(sure=2.0, calm=True) if getattr(g.net, "sure", None) is not None else {}))
    if few:
        first = first or p
        print(mode, [x.shape for x in p], "mean change of the pose against the first mode", [round(float(np.abs(x - y).mean()), 4) for x, y in zip(p, first)], flush=True)
        continue
    np.savez(f"outputs/caf_improve/pred/{c}_soft_{run}_{mode}.npz", **{str(i): x for i, x in enumerate(p)})
    S(f"soft_{run}_{mode}", p)
    np.savez(f"outputs/caf_improve/pred/{c}_soft_{run}_{mode}_clips.npz", n=S.n, **S.last)
    first = first or S.last
    i, o = np.random.default_rng(0).integers(len(p), size=(4000, len(p))), []
    for k in S.last:
        d = np.asarray(S.last[k], float) - np.asarray(first[k], float)
        b = d[i].mean(1) if k in ("body", "hand") else 100 * d[i].sum(1) / S.n[i].sum(1)
        o.append(f"{k} {d.mean() if k in ('body', 'hand') else 100 * d.sum() / S.n.sum():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
    print(f"   {mode} against {modes[0]}:", "; ".join(o), flush=True)
