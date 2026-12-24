"""Plans of the training sentences by the planners that have not seen them, for a finished run that did not store them. (GPU)

The run must have been trained with method.save_planner=true. `method.refiner.again=true` needs these plans.
usage: train_plans.py <corpus> <experiment>        writes train_plans.json into the folder of the newest run with planners
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
from kit import split
from redecode import config

from methods.plan_render_refine.planner import plan
from slp.registry import get_method
from slp.tracking.run import RunContext


def found(plans, names):
    """share of the clips' signs that the plans contain"""
    hit = sum(sum(min(p.count(g), q.count(g)) for g in set(q)) for p, q in zip(plans, names))
    return hit / max(1, sum(map(len, names)))


def main(c, experiment):
    run = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/checkpoints/planner0.pt"), key=lambda f: f.stat().st_mtime).parents[1]
    m = get_method("plan_render_refine")(config(run), RunContext(Path("/dev/shm/redecode"), 0, logging.getLogger("plans")))
    m.load(run / "checkpoints")
    windows, name = json.loads((run / "signs.json").read_text()), {}
    for x in split(c, "train").inputs:
        if windows[x["name"]]:
            name[x["text"]] = [q[0] for q in windows[x["name"]]]
    texts, K = sorted(name), len(m.planners)
    fold = np.random.default_rng(1).integers(0, K, len(texts))  # as in planner.cross_fit
    print(run, "|", len(texts), "sentences |", K, "planners", flush=True)
    out = {}
    for k, net in enumerate(m.planners):
        new, old = ([t for t, f in zip(texts, fold) if (f == k) == s] for s in (True, False))
        p = [m._resolved(t, q) if m.plan == "self" else q for t, q in zip(new, plan([net], new))]
        out.update(zip(new, p))
        q = [m._resolved(t, q) if m.plan == "self" else q for t, q in zip(old[:200], plan([net], old[:200]))]
        a, b = found([g for g, _ in p], [name[t] for t in new]), found([g for g, _ in q], [name[t] for t in old[:200]])
        print(f"planner {k + 1}: finds {100 * a:.1f} % of the signs in its {len(new)} held-out sentences, {100 * b:.1f} % in sentences it was trained on", flush=True)
        assert b > a + 0.05, "these sentences do not look held out: the folds do not match"
    (run / "train_plans.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(*sys.argv[1:])
