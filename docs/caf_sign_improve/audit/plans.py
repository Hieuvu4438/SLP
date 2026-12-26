"""Collect the gloss-free sign plans of the finished plan runs for the anchor experiments (train and validation only).

usage: plans.py <corpus> ...  ->  outputs/caf_improve/plans/<corpus>.json
  train   {clip: [[sign, start, end], ...]}  borders as fractions of the clip, read off the motion
  unseen  {sentence: [sign, ...]}            plan of a planner that did not see the sentence (empty where a plan needs no planner)
  val     [[sign, ...], ...]                 in the order of the validation split
"""

import json
import sys
from pathlib import Path

import torch
from common import split

from methods.plan_render_refine.content import content_words
from methods.plan_render_refine.planner import LANGUAGE

RUN = dict(
    phoenix="prr_final_phoenix/plan_render_refine/seed0_20261224-175356-728385",
    csl="prr_final_csl/plan_render_refine/seed0_20261224-200108-094816",
    how2sign="prr_final_how2sign/plan_render_refine/seed0_20261224-224424-084406",
)
for c in sys.argv[1:]:
    run = Path("outputs/runs") / RUN[c]
    cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    signs = json.loads((run / "signs.json").read_text())
    train = {}
    for n, y in zip(cache["names"], cache["y"]):
        t = max(4 * len(y), signs[n][-1][2] if signs.get(n) else 0)
        train[n] = [[g, round(a / t, 4), round(e / t, 4)] for g, a, e in signs.get(n, [])]
    texts = [x["text"] for x in split(c).inputs]
    if c == "csl":
        unseen = {t: q[0] for t, q in json.loads((run / "train_plans.json").read_text()).items()}
        plans = json.loads((run / "plans.json").read_text())
        assert [p["text"] for p in plans] == texts
        val = [p["signs"] for p in plans]
    else:
        unseen, val = {}, [content_words(t, LANGUAGE[c]) for t in texts]
        same = [content_words(t, LANGUAGE[c]) == [g for g, *_ in train[n]] for n, t in zip(cache["names"][:3000], cache["texts"][:3000])]
        print(c, "training plans equal to the words of the sentence:", sum(same) / len(same))
        if (run / "plans.json").exists():
            print("val plans equal to the finished run:", sum(p["signs"] == v for p, v in zip(json.loads((run / "plans.json").read_text()), val)) / len(val))
    Path(f"outputs/caf_improve/plans/{c}.json").write_text(json.dumps(dict(train=train, unseen=unseen, val=val), ensure_ascii=False))
    print(c, len(train), "clips,", sum(not q for q in train.values()), "without a plan,", len(unseen), "unseen plans,", len(val), "val")
