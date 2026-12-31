"""Sign plans of sentences without a recording, by the stored planners of a run (CSL-Daily). GPU, or cpu for a check.
usage: crowd_plans.py <run folder> <sentences.json> <out.json> [device=cuda]        sentences `val` = compare with the plans stored for the validation split"""
import json
import sys
from pathlib import Path

import torch

from slp.planning.planner import LANGUAGE, Planner, plan

run, source, target = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
dev = dict(q.split("=") for q in sys.argv[4:]).get("device", "cuda")
first = int(dict(q.split("=") for q in sys.argv[4:]).get("first", 10**9))
d = torch.load(run / "checkpoints/model.pt", map_location="cpu", weights_only=False)
signs = d["planner_signs"]
del d
import yaml  # noqa: E402

name = yaml.safe_load((run / "config.yaml").read_text())["method"]["language_model"]
nets = []
for f in sorted((run / "checkpoints").glob("planner*.pt")):
    net = Planner(name, LANGUAGE["csl"], signs)
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    nets.append((net.half() if dev == "cuda" else net.float()).to(dev).eval())
print(len(nets), "planners,", len(signs), "signs", flush=True)
if source == "val":
    import kit
    texts, stored = [x["text"] for x in kit.split("csl").inputs][:first], json.load(open("outputs/caf_improve/plans/csl.json"))["val"]
else:
    texts, stored = json.load(open(source))[:first], None
out = [g for g, _ in plan(nets, texts)]
if stored:
    print("equal to the stored plans:", sum(a == b for a, b in zip(out, stored)), "of", len(out))
json.dump(out, open(target, "w"), ensure_ascii=False)
