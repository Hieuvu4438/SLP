"""What does every further pass of a trained `refine` add? One network, stopped after 0 (the prototypes), 1, 2, ... passes, with its own clip lengths.

usage: passes.py <corpus> <run folder> [most passes]   (validation; needs the scorer of docs/slp_redesign/audit)"""

import json
import sys
from pathlib import Path

import kit
import numpy as np
import yaml

from methods.sign_residual_refine.infer import Generator

c, run = sys.argv[1], Path(sys.argv[2])
assert json.loads((run / "meta.json").read_text())["eval_split"] == "val"
hp = yaml.safe_load((run / "config.yaml").read_text())["method"]
g, va = Generator(run / "checkpoints/model.pt"), kit.split(c)
plans = json.loads((run / "checkpoints/plans.json").read_text())
S, last = kit.Scorer(c), None
for k in range(int(sys.argv[3]) + 1 if len(sys.argv) > 3 else g.net.steps + 1):
    out = g(va.inputs, [plans[x["name"]] for x in va.inputs], stretch=hp["stretch"][c], passes=k)
    S(f"{run.parts[-3]}: {k} passes", out)
    now = {q: np.asarray(v, float) for q, v in S.last.items()}
    if last:
        print("   against one pass less: " + " ".join(f"{q} {(now[q] - last[q]).mean():+.3f}" for q in ("body", "hand")), flush=True)
    last = now
