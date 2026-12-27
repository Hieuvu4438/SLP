"""How much of a sign does each renderer convey when the plan is right? The compact renderer (plan_render_refine, no gloss) with the
true signs of the clips, written in its own names as for the network with a language model (oracle_plan.py). Diagnosis only. (CPU)

usage: compact_oracle.py <corpus> [own] [oracle] [x]     x = the rendering before the transport
-> outputs/caf_improve/pred/<corpus>_compact_<what>.npz, scores in outputs/slp_redesign/scores.jsonl
"""

import json
import logging
import sys
from pathlib import Path

import kit
import numpy as np
from redecode import config, newest

from slp.registry import get_method
from slp.tracking.run import RunContext

c, *what = sys.argv[1:]
run = newest(f"prr_final_{c}")
out = Path("/dev/shm/compact_oracle")
out.mkdir(exist_ok=True)
m = get_method("plan_render_refine")(config(run), RunContext(out, 0, logging.getLogger("compact")))
m.load(run / "checkpoints")
va, S = kit.split(c), kit.Scorer(c)
rows = {r["name"]: r for r in json.loads((run / "plans.json").read_text())}
texts, frames = [x["text"] for x in va.inputs], [rows[x["name"]]["frames"] for x in va.inputs]
own = [(rows[x["name"]]["signs"], rows[x["name"]]["p"]) for x in va.inputs]
known = set(m.vocab)
true = json.load(open(f"outputs/caf_improve/plans/{c}_oracle.json"))["val"]
print(run, "|", m.plan, f"| {len(known)} signs | {100 * np.mean([w in known for q in true for w in q]):.1f} % of the true names are known to it", flush=True)
plans = dict(own=own, oracle=[(q or [""], [1.0] * max(1, len(q))) for q in true])
for w in [w for w in what if w != "x"] or ["own", "oracle"]:
    for bare in (False, True) if "x" in what else (False,):
        y = m._generate(plans[w], texts, frames, m.hparams["decode"] | (dict(refine_steps=0) if bare else {}))
        name = f"compact_{w}" + "_x" * bare
        np.savez(f"outputs/caf_improve/pred/{c}_{name}.npz", **{str(i): v for i, v in enumerate(y)})
        S(name, y)
