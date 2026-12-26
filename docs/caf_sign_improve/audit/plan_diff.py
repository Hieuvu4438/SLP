"""Which validation plans of CSL do the stored planners not give again, and does the batch make-up explain it? (GPU, validation only)"""

import json
import sys
from pathlib import Path

import torch
import yaml
from common import split

from methods.plan_render_refine.content import content_words
from methods.plan_render_refine.names import resolve
from methods.plan_render_refine.planner import LANGUAGE, Planner, plan

run = Path("outputs/runs/prr_final_csl/plan_render_refine/seed0_20261224-200108-094816")
dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
d = torch.load(run / "checkpoints/model.pt", map_location="cpu", weights_only=False)
name = yaml.safe_load((run / "config.yaml").read_text())["method"]["language_model"]
old = [(p["text"], p["signs"]) for p in json.loads((run / "plans.json").read_text())]
assert [t for t, _ in old] == [x["text"] for x in split("csl", "val").inputs]
texts = [t for t, _ in old]


def compare(tag, nets, order):
    told = dict(zip(order, (resolve(g, content_words(t, LANGUAGE["csl"]), d["asks"]) or [""] for t, (g, _) in zip(order, plan(nets, order)))))
    bad = [(t, a, told[t]) for t, a in old if told[t] != a]
    print(f"{tag}: equal {1 - len(bad) / len(old):.4f}", flush=True)
    return bad


nets = []
for f in sorted((run / "checkpoints").glob("planner*.pt")):
    net = Planner(name, LANGUAGE["csl"], d["planner_signs"]).to(dev)
    print(f.name, net.load_state_dict(torch.load(f, map_location="cpu")), next(iter(torch.load(f, map_location="cpu").values())).dtype)
    nets.append(net.eval())
compare("full precision, order of the split", nets, texts)
nets = [n.half() for n in nets]
bad = compare("half precision, order of the split", nets, texts)
compare("half precision, sorted unique sentences", nets, sorted(set(texts)))
for t, a, b in bad[:6]:
    print(t, "|", " ".join(a), "|", " ".join(b))
