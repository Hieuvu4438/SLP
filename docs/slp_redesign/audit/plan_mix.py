"""A plan that leaves out what the planner is unsure of and takes the words of the sentence that it forgot. (CPU)

cut   planned signs with a lower probability are left out
floor words of the sentence without a planned sign are added behind the sign of the word before, under the name that the
      word-to-sign table prefers, if t(name | word) is at least this
First table: training sentences, plans of planners that have not seen them, against the names read off the motion (no gloss).
Then the given settings are rendered for the validation split, without the transport.
usage: plan_mix.py <corpus> <experiment> <cut>:<floor> ...       floor 2 = nothing is added; cut 0 = nothing is left out
"""

import json
import logging
import sys
from collections import Counter

import numpy as np
from kit import Scorer, save, split
from plan_check import distance
from redecode import config, newest

from methods.plan_render_refine.content import content_words
from methods.plan_render_refine.names import RARE
from slp.registry import get_method
from slp.tracking.run import RunContext


def mixed(words, plan, asks, cut, floor):
    """(signs, probabilities) -> the same with the rule applied"""
    q = [(g, p) for g, p in zip(*plan) if p >= cut]
    at = -1
    for w in words:
        can = asks.get(w, {})
        have = [k for k, (g, _) in enumerate(q) if g == w or (g != RARE and g in can)]
        if have:
            at = have[0]
        elif can and max(can.values()) >= floor:
            g = max(can, key=can.get)
            at += 1
            q.insert(at, (w if g == RARE else g, max(can.values())))
    q = q or list(zip(*plan))
    return [g for g, _ in q], [p for _, p in q]


def main(c, experiment, *settings):
    from pathlib import Path

    run = newest(experiment)
    cfg = config(run)
    cfg["method"]["decode"]["refine_steps"] = 0
    out = Path("/dev/shm/redecode")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("plan_mix")))
    m.load(run / "checkpoints")
    asks, tr = m.words.asks, split(c, "train")
    named, unseen = (json.loads((run / f"{k}.json").read_text()) for k in ("signs", "train_plans"))
    true = {}
    for r in (tr.inputs[i] for i in range(len(tr.inputs))):
        q = [z[0] for z in named.get(r["name"], [])]
        if len(q) > len(true.get(r["text"], [])):
            true[r["text"]] = q
    texts = sorted(set(true) & set(unseen))
    said = {t: content_words(t, m.lang) for t in texts}
    count = Counter(g for q in true.values() for g in q)
    print(len(texts), "sentences,", len(count), "names", flush=True)

    def check(P):
        hit = sum(len(set(P[t]) & set(true[t])) for t in texts)
        a, b = sum(len(set(true[t])) for t in texts), sum(len(set(P[t])) for t in texts)
        err = sum(distance(P[t], true[t]) for t in texts) / sum(len(true[t]) for t in texts)
        return f"signs {np.mean([len(P[t]) for t in texts]):.2f} reached {100 * hit / a:.1f} right {100 * hit / b:.1f} F1 {200 * hit / (a + b):.1f} WER {100 * err:.1f}"

    print("true length", round(float(np.mean([len(true[t]) for t in texts])), 2), "| words of the sentence:", check(said), flush=True)
    for cut in (0, 0.05, 0.1, 0.2, 0.3):
        for floor in (2, 0.7, 0.5, 0.3):
            print(f"cut {cut} floor {floor}:", check({t: mixed(said[t], unseen[t], asks, cut, floor)[0] for t in texts}), flush=True)
    va, S = split(c), Scorer(c)
    rows = {r["name"]: r for r in json.loads((run / "plans.json").read_text())}
    for s in settings:
        cut, floor = map(float, s.split(":"))
        plans = {x["text"]: mixed(content_words(x["text"], m.lang), (rows[x["name"]]["signs"], rows[x["name"]]["p"]), asks, cut, floor) for x in va.inputs}
        m._plans = lambda texts, plans=plans: [plans[t] for t in texts]
        y = m.predict([va.inputs[i] for i in range(len(va.inputs))])
        tag = f"{experiment}[plan {cut:g} {floor:g},refine_steps=0]"
        print(f"{np.mean([len(q[0]) for q in plans.values()]):.2f} signs per sentence", flush=True)
        S(tag, y)
        save(f"{c}_{tag}", y)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(*sys.argv[1:])
