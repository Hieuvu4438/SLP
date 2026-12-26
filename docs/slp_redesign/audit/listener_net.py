"""A network as the listener: does a plan from which it recovers the sentence give better signing? (GPU, CSL)

Listener: mBART, names of the signs -> sentence, learned on the training sentences of folds 1-4 (names read off the motion, no
gloss). It scores the plans that the planners draw (plan_decode.py); the choice mixes this score with the agreement among the
draws. The weight is chosen on the sentences of fold 0, which neither the listener nor planner 0 has seen, against their names.
Then the validation clips are rendered (no transport) from: the beam plan (as now), the plan with the best agreement, the plan of
the listener, and the candidate with the best F1 against the gloss (oracle, diagnosis: what a perfect choice would give).

Decision, written down before the run: go on only if the listener adds 1 point of F1 on fold 0 AND the signs that are read in the
rendered motion rise by 1.5 points with a 95 % interval above 0, Body and Hand no more than 0.03 worse than the beam plan.
usage: listener_net.py <run> <drawn_train.json> <risk.json> [limit=<sentences, for a trial>]
"""

import json
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from kit import ROOT, Scorer, pack, split
from listener import sentence
from redecode import config

from methods.plan_render_refine.names import RARE
from methods.plan_render_refine.planner import language_model
from slp.registry import get_method
from slp.tracking.run import RunContext

DEV = "cuda" if torch.cuda.is_available() else "cpu"
auto = lambda: torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda")


def batch(tok, plans, texts):
    x = tok([" ".join(g for g in p if g != RARE) or "?" for p in plans], text_target=texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    x["labels"][x["labels"] == tok.pad_token_id] = -100
    return x.to(DEV)


def learn(tok, net, pairs, epochs=8, size=32, lr=3e-5):
    rng, opt = np.random.default_rng(0), torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    total, i = epochs * math.ceil(len(pairs) / size), 0
    net.train()
    for e in range(epochs):
        o, s = rng.permutation(len(pairs)), 0.0
        for k in range(0, len(o), size):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (i + 1) / 200) * max(0.05, 1 - i / total)
            q = [pairs[j] for j in o[k : k + size]]
            x = batch(tok, [p for _, p in q], [t for t, _ in q])
            with auto():
                z = net(**x).logits
            loss = torch.nn.functional.cross_entropy(z.float().flatten(0, 1), x["labels"].flatten(), ignore_index=-100, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            i, s = i + 1, s + loss.item()
        print(f"listener epoch {e + 1}: {s / math.ceil(len(pairs) / size):.3f}", flush=True)
    net.eval()


@torch.no_grad()
def hear(tok, net, texts, cands, size=256):
    """mean log p(token of the sentence | plan) -> one array per sentence"""
    flat = sorted(((i, j) for i, q in enumerate(cands) for j in range(len(q))), key=lambda z: len(texts[z[0]]))
    out = [np.zeros(len(q)) for q in cands]
    for s in range(0, len(flat), size):
        b = flat[s : s + size]
        x = batch(tok, [cands[i][j] for i, j in b], [texts[i] for i, _ in b])
        with auto():
            lp = net(**x).logits.float().log_softmax(-1)
        on = x["labels"] != -100
        v = (lp.gather(-1, x["labels"].clamp_min(0)[..., None])[..., 0] * on).sum(1) / on.sum(1)
        for (i, j), u in zip(b, v.cpu().numpy()):
            out[i][j] = u
    return out


def order(q, first=()):
    c, first = Counter(tuple(z) for z in q if z), [tuple(z) for z in first]
    o = first + [z for z in c if z not in first]
    return o, [c[z] for z in o]


def main(run, drawn, risk, *opts):
    run, limit = Path(run), int(dict(z.split("=") for z in opts).get("limit", 0)) or None
    tr, va, d, t0 = split("csl", "train"), split("csl"), pack("csl"), time.time()
    named = json.loads((run / "signs.json").read_text())
    count, names = Counter(g for q in named.values() for g in {z[0] for z in q}), {}
    for r in (tr.inputs[i] for i in range(len(tr.inputs))):
        q = [g if count[g] >= 5 else RARE for g, _, _ in named.get(r["name"], [])]
        if len(q) > len(names.get(r["text"], [])):
            names[r["text"]] = q
    texts = sorted(json.loads((run / "train_plans.json").read_text()))
    fold = dict(zip(texts, np.random.default_rng(1).integers(0, 5, len(texts))))
    D, K = json.loads(Path(drawn).read_text()), json.loads(Path(risk).read_text())
    torch.manual_seed(0)
    tok, net = language_model("facebook/mbart-large-cc25", "zh_CN")
    net.to(DEV)
    learn(tok, net, [(t, names[t]) for t in texts if fold[t] and names.get(t)][:limit], epochs=1 if limit else 8)
    vote = defaultdict(Counter)
    for n, w in zip(d["names"], d["windows"]):
        for g, a, b in named[n]:
            for h, u, v in w:
                if min(b, v) > max(a, u):
                    vote[g][h] += min(b, v) - max(a, u)
    word, ref = {g: v.most_common(1)[0][0] for g, v in vote.items()}, {x["text"]: x["gloss"].split() for x in va.inputs}

    def candidates(ts, C, true, w):
        H = hear(tok, net, ts, [c for c, _ in C])
        R = [sentence(t, c, n, {}, {}, true[t], w) for t, (c, n) in zip(ts, C)]
        z = lambda v: (v - v.mean()) / (v.std() + 1e-6)
        return [z(f[:, 0]) for f, _, _ in R], [z(h) for h in H], [r[1] for r in R], [r[2] for r in R]

    def score(S, E, pick, ids):
        a, e = (np.array([v[i][pick[i]] for i in ids]).sum(0) for v in (S, E))
        return 200 * a[0] / (a[1] + a[2]), 100 * e[0] / e[1]

    ts = [t for t in texts if not fold[t] and names.get(t) and any(D[t])][:limit]
    A, H, S, E = candidates(ts, [order(D[t]) for t in ts], names, {})
    P = {w: [int(np.argmax(a + w * h)) for a, h in zip(A, H)] for w in (0, 0.25, 0.5, 1, 2, 4, 1e6)}
    print(f"fold 0, {len(ts)} sentences, against the names; weight of the listener: F1, WER")
    for w, p in P.items():
        print(f"   {w:9g} " + "%.1f %.1f" % score(S, E, p, range(len(ts))))
    half, mix = np.random.default_rng(2).permutation(len(ts)) % 2, [0] * len(ts)
    for h in (0, 1):
        w = max(P, key=lambda w: score(S, E, P[w], np.flatnonzero(half == h))[0])
        for i in np.flatnonzero(half != h):
            mix[i] = P[w][i]
    g = [score(S, E, mix, i)[0] - score(S, E, P[0], i)[0] for i in np.random.default_rng(3).integers(0, len(ts), (1000, len(ts)))]
    best = max(P, key=lambda w: score(S, E, P[w], range(len(ts)))[0])
    print(f"   the listener adds, F1: {np.mean(g):+.2f} [{np.quantile(g, .025):+.2f}, {np.quantile(g, .975):+.2f}]; weight for validation {best} ({(time.time() - t0) / 60:.0f} min)", flush=True)

    ts = K["texts"][:limit]
    C = [order(q, [b] if b else []) for q, b in zip(K["drawn"], K["beam"])][: len(ts)]
    A, H, S, E = candidates(ts, C, ref, word)
    pick = dict(beam=[0] * len(ts), agreement=[int(np.argmax(a)) for a in A], listener=[int(np.argmax(a + best * h)) for a, h in zip(A, H)],
                oracle=[int(np.argmax([h / (a + b) for h, a, b in s])) for s in S])
    for a, p in pick.items():
        print(f"validation, {a:10s} F1 %.1f WER %.1f against the glosses" % score(S, E, p, range(len(ts))), flush=True)
    del net
    torch.cuda.empty_cache()
    if limit:
        return
    cfg = config(run)
    cfg["method"]["decode"]["refine_steps"] = 0
    out = Path("/dev/shm/redecode")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("listener_net")))
    m.load(run / "checkpoints")
    m.planners, ix, scorer, last = [], {t: k for k, t in enumerate(ts)}, Scorer("csl"), {}
    for a, p in pick.items():
        q = [m._resolved(t, (list(c[k]), [1.0] * len(c[k]))) for t, (c, _), k in zip(ts, C, p)]
        m._plans = lambda texts, q=q: [q[ix[t]] for t in texts]
        scorer(f"listener_net {a}", m.predict([va.inputs[i] for i in range(len(va.inputs))]))
        last[a] = {k: np.asarray(v) for k, v in scorer.last.items()}
    np.savez(ROOT / "listener_net.npz", signs=scorer.n, **{f"{a}|{k}": v for a, r in last.items() for k, v in r.items()})
    _, group = np.unique([x["text"] for x in va.inputs], return_inverse=True)
    pull = np.random.default_rng(0).integers(0, group.max() + 1, (2000, group.max() + 1))
    for a in ("agreement", "listener", "oracle"):
        for k in last["beam"]:
            x = (last[a][k].astype(float) - last["beam"][k]).reshape(len(group), -1).sum(1) if k not in ("body", "hand") else last[a][k] - last["beam"][k]
            u, v = np.bincount(group, x), np.bincount(group, scorer.n if k not in ("body", "hand") else None)
            z, f = u[pull].sum(1) / v[pull].sum(1), 1 if k in ("body", "hand") else 100
            print(f"{a} - beam, {k:8s} {f * u.sum() / v.sum():+.3f} [{f * np.quantile(z, .025):+.3f}, {f * np.quantile(z, .975):+.3f}]", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(*sys.argv[1:])
