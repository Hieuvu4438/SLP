"""Gloss-free sign plans for the sentences of a split. Reads names and sentences only; no motion and no gloss is used.

usage: new_plans.py <corpus> <val|test>      -> outputs/caf_improve/plans/<corpus>_<split>.json {name: [sign, ...]}
PHOENIX, How2Sign: content words of the sentence. CSL: the five cross-fitted planners of the finished plan run (GPU).
On val the result is compared with the stored plans: it has to be the same rule that the validation scores used.
"""

import json
import sys
from pathlib import Path

import torch
import yaml
from common import CORPORA

from methods.plan_render_refine.content import content_words
from methods.plan_render_refine.planner import LANGUAGE
from slp.data.sign_smplx import load_sign_smplx_split

c, part = sys.argv[1:3]
assert part in ("val", "test")  # test sentences: allowed by the user on 25/12 for the one report run


def read(part):
    return [dict(name=x["name"], text=x["text"]) for x in load_sign_smplx_split(yaml.safe_load(Path(CORPORA[c][0]).read_text()), part).inputs]


inputs = read(part)
if c == "csl":
    from methods.plan_render_refine.names import resolve
    from methods.plan_render_refine.planner import Planner, plan

    run = next(Path("outputs/runs/prr_final_csl/plan_render_refine").glob("seed0_20261224-200108-094816/checkpoints"))
    d = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    name = yaml.safe_load((run.parent / "config.yaml").read_text())["method"]["language_model"]
    nets = []
    for f in sorted(run.glob("planner*.pt")):
        net = Planner(name, LANGUAGE[c], d["planner_signs"]).cuda()
        net.load_state_dict(torch.load(f, map_location="cpu"))
        nets.append(net.half().eval())

    def tell(texts):
        """beam search of all planners, then a planned sign without a name becomes the word of the sentence behind it (Method._resolved)"""
        return {t: resolve(g, content_words(t, LANGUAGE[c]), d["asks"]) or [""] for t, (g, _) in zip(texts, plan(nets, texts))}

    if part == "test":  # no test plans unless the planners give the validation plans again
        val, old = read("val"), json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
        known = [x["text"] for x in val]  # every sentence in the order of the split, as in the old run: the batches decide close calls
        again = tell(known)
        same = sum(again[x["text"]] == q for x, q in zip(val, old)) / len(old)
        print("validation plans given again:", same)
        assert same >= 0.98
    texts = [x["text"] for x in inputs]
    told = tell(texts)
    signs = [told[x["text"]] for x in inputs]
    print(len(nets), "planners,", len(texts), "sentences")
else:
    signs = [content_words(x["text"], LANGUAGE[c]) for x in inputs]
if part == "val":
    old = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    print("equal to the stored validation plans:", sum(a == b for a, b in zip(signs, old)) / len(old))
names = [x["name"] for x in inputs]
assert len(set(names)) == len(names)
Path(f"outputs/caf_improve/plans/{c}_{part}.json").write_text(json.dumps(dict(zip(names, signs)), ensure_ascii=False))
print(c, part, len(signs), "sentences,", round(sum(map(len, signs)) / len(signs), 2), "signs each,", sum(not q for q in signs), "without a sign")
