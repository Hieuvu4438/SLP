"""Gloss-free sign plans of the other wordings, by the rule that made the plans of the sentences themselves (new_plans.py). (validation)
PHOENIX, How2Sign: content words. CSL: the five cross-fitted planners (GPU). usage: reword_plans.py <corpus>
-> outputs/caf_improve/plans/<corpus>_wording<k>.json {val: [[sign, ...], ...]} for k = 1, 2, 3, read by together.py as <name>@<corpus>_wording<k>~<k>"""
import json
import sys
from pathlib import Path

import kit
import torch
import yaml

from methods.plan_render_refine.content import content_words
from methods.plan_render_refine.planner import LANGUAGE

c = sys.argv[1]
W = json.load(open(f"outputs/slp_research/reword/{c}_val.json"))
texts = [x["text"] for x in kit.split(c).inputs]
old = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
say = [[(W[t] + [t] * 3)[k] for t in texts] for k in range(3)]
if c == "csl":
    from methods.plan_render_refine.names import resolve
    from methods.plan_render_refine.planner import Planner, plan

    run = next(Path("outputs/runs/prr_final_csl/plan_render_refine").glob("seed0_20261224-200108-094816/checkpoints"))
    d = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    name, nets = yaml.safe_load((run.parent / "config.yaml").read_text())["method"]["language_model"], []
    for f in sorted(run.glob("planner*.pt")):
        net = Planner(name, LANGUAGE[c], d["planner_signs"]).cuda()
        net.load_state_dict(torch.load(f, map_location="cpu"))
        nets.append(net.half().eval())
    tell = lambda q: [resolve(g, content_words(t, LANGUAGE[c]), d["asks"]) or [""] for t, (g, _) in zip(q, plan(nets, q))]  # noqa: E731
else:
    tell = lambda q: [content_words(t, LANGUAGE[c]) for t in q]  # noqa: E731
print("plans of the sentences given again:", sum(a == b for a, b in zip(tell(texts), old)) / len(old))
for k, q in enumerate(say, 1):
    p = tell(q)
    print(f"wording {k}: same plan {sum(a == b for a, b in zip(p, old)) / len(p):.2f}, signs shared with it {sum(len(set(a) & set(b)) for a, b in zip(p, old)) / sum(len(set(b)) for b in old):.2f}, signs {sum(map(len, p)) / sum(map(len, old)):.2f} of the usual number")
    Path(f"outputs/caf_improve/plans/{c}_wording{k}.json").write_text(json.dumps(dict(val=p), ensure_ascii=False))
