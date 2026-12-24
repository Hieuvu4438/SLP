"""The plan with the smallest expected error instead of the likeliest one (minimum Bayes risk). (GPU, validation)

The planners give a distribution over sequences of signs. Beam search looks for its highest point, which for a flat
distribution can be a rare and short sequence. Here sequences are drawn, and the one that agrees best with all others is shown.
    draw   steps are drawn from the mean of the planners; symbols below `eps` are left out, for label smoothing puts a
           little weight on every sign
    gain   agreement of two sequences: f1 = signs in common, order = 1 - edit distance / length, both = their mean
First table: training sentences, each with the planner that has not seen it, against the names read off the motion (no gloss).
Second table: validation sentences with all planners, rendered without the transport.
usage: plan_decode.py <corpus> <experiment> [samples=64] [eps=0.02] [limit=<sentences>] [seen=0]
"""

import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from kit import Scorer, save, split
from numba import njit
from plan_check import distance
from redecode import config, newest

from methods.plan_render_refine.names import RARE
from methods.plan_render_refine.planner import BOS, EOS, plan
from slp.registry import get_method
from slp.tracking.run import RunContext


@torch.no_grad()
def draw(nets, texts, n=64, eps=0.02, longest=45, batch=8, seed=0):
    """n sequences of sign indices per sentence"""
    dev = nets[0].emb.device
    gen, out = torch.Generator(dev).manual_seed(seed), [None] * len(texts)
    order = np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), batch):
        ids = order[s : s + batch]
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            memory = [tuple(z.repeat_interleave(n, 0) for z in net.encode([texts[i] for i in ids])) for net in nets]
        y, on = torch.full((len(ids) * n, 1), BOS, device=dev), torch.ones(len(ids) * n, dtype=torch.bool, device=dev)
        for _ in range(longest):
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                p = sum(net.step(y, None, *h)[:, -1].float().softmax(-1) for net, h in zip(nets, memory)) / len(nets)
            p[:, BOS] = 0
            p = torch.where(p >= torch.minimum(p.amax(-1, keepdim=True), torch.tensor(eps, device=dev)), p, 0.0)
            z = torch.multinomial(p, 1, generator=gen)[:, 0]
            z = torch.where(on, z, EOS)
            on = on & (z != EOS)
            y = torch.cat((y, z[:, None]), 1)
            if not on.any():
                break
        y = y[:, 1:].view(len(ids), n, -1).cpu().numpy()
        for i, q in zip(ids, y):
            out[i] = [tuple(int(k) for k in r[: list(r).index(EOS)] if k > 1) if EOS in r else tuple(int(k) for k in r) for r in q]
    return out


@njit(cache=True)
def edits(a, b):
    d = np.arange(len(b) + 1)
    for i in range(len(a)):
        e, d[0] = d[0], i + 1
        for j in range(len(b)):
            v = min(d[j + 1] + 1, d[j] + 1, e + (a[i] != b[j]))
            e, d[j + 1] = d[j + 1], v
    return d[-1]


def agree(cands, drawn):
    """[candidates, 2]: mean F1 of the signs and mean 1 - edit distance / longer length, over the drawn sequences"""
    D = [(np.array(q, np.int64), set(q)) for q in drawn]
    out = np.zeros((len(cands), 2))
    for i, c in enumerate(cands):
        a, A = np.array(c, np.int64), set(c)
        for b, B in D:
            out[i] += 2 * len(A & B) / max(1, len(A) + len(B)), 1 - edits(a, b) / max(1, len(a), len(b))
    return out / len(D)


def choose(nets, texts, beams, n, eps):
    """{rule: [signs per sentence]}"""
    signs = nets[0].signs
    drawn = draw(nets, texts, n, eps)
    out = {k: [] for k in ("f1", "order", "both")}
    for q, b in zip(drawn, beams):
        q = [z for z in q if z] or [()]
        cands = list(dict.fromkeys([tuple(nets[0].index[g] for g in b), *q]))
        u = agree(cands, q)
        for k, v in (("f1", u[:, 0]), ("order", u[:, 1]), ("both", u.mean(1))):
            out[k].append([signs[j - 2] for j in cands[int(np.argmax(v))]])
    return out, [[[signs[j - 2] for j in z] for z in q] for q in drawn]


def table(P, true):
    hit = sum(len(set(p) & set(t)) for p, t in zip(P, true))
    a, b = sum(len(set(t)) for t in true), sum(len(set(p)) for p in P)
    err = sum(distance(p, t) for p, t in zip(P, true)) / sum(map(len, true))
    return f"signs {np.mean([len(p) for p in P]):.2f} (true {np.mean([len(t) for t in true]):.2f}) reached {100 * hit / a:.1f} right {100 * hit / b:.1f} F1 {200 * hit / (a + b):.1f} WER {100 * err:.1f}"


def main(c, experiment, *opts):
    o = dict(samples=64, eps=0.02, limit=0, seen=0) | {k: float(v) for k, v in (z.split("=") for z in opts)}
    n, eps = int(o["samples"]), o["eps"]
    run = newest(experiment)
    cfg = config(run)
    cfg["method"]["decode"]["refine_steps"] = 0
    out = Path("/dev/shm/redecode")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("plan_decode")))
    m.load(run / "checkpoints")
    va, tr = split(c), split(c, "train")
    if not o["seen"]:
        named = json.loads((run / "signs.json").read_text())
        count, names = Counter(g for q in named.values() for g in {z[0] for z in q}), {}
        for r in (tr.inputs[i] for i in range(len(tr.inputs))):
            q = [g if count[g] >= 5 else RARE for g, _, _ in named.get(r["name"], [])]
            if len(q) > len(names.get(r["text"], [])):
                names[r["text"]] = q
        texts = sorted(json.loads((run / "train_plans.json").read_text()))  # the same folds as cross_fit
        fold = np.random.default_rng(1).integers(0, len(m.planners), len(texts))
        got, true, t0, seen = {}, [], time.time(), {}
        for k, net in enumerate(m.planners):
            q = [t for t, f in zip(texts, fold) if f == k and names.get(t)][: int(o["limit"]) or None]
            true += [names[t] for t in q]
            beam = [g for g, _ in plan([net], q)]
            z, d = choose([net], q, beam, n, eps)
            seen.update(zip(q, d))
            for a, b in (("beam", beam), *z.items()):
                got.setdefault(a, []).extend(b)
            print(f"planner {k + 1}: {(time.time() - t0) / 60:.1f} min", flush=True)
        for a, P in got.items():
            print(f"train, unseen | {a:6s}", table(P, true), flush=True)
        if not o["limit"]:  # for names_again.py
            (Path("outputs/slp_redesign/plan") / f"{c}_{experiment}_drawn_train.json").write_text(json.dumps(seen, ensure_ascii=False))
    text = sorted({x["text"] for x in va.inputs})[: int(o["limit"]) or None]
    P = plan(m.planners, text)
    z, drawn = choose(m.planners, text, [g for g, _ in P], n, eps)
    (Path("outputs/slp_redesign/plan") / f"{c}_{experiment}_risk.json").write_text(json.dumps(dict(texts=text, beam=[g for g, _ in P], drawn=drawn, **z), ensure_ascii=False))
    if o["limit"]:
        return
    S, ix = Scorer(c), {t: k for k, t in enumerate(text)}
    for a, q in (("beam", [g for g, _ in P]), *z.items()):
        q = [m._resolved(t, (g, [1.0] * len(g))) for t, g in zip(text, q)]
        m._plans = lambda texts, q=q: [q[ix[t]] for t in texts]
        y = m.predict([va.inputs[i] for i in range(len(va.inputs))])
        print(a, f"signs per clip {np.mean([len(g) for g, _ in q]):.2f}", flush=True)
        S(f"{experiment} plan {a}", y)
        save(f"{c}_{experiment} plan {a}", y)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(*sys.argv[1:])
