"""Stored transport network of noise_place.py with another beginning: no noise, another draw, the mean of draws. (CPU)
usage: start_test.py <corpus> <experiment> <variant> <noise>/<seed>[+<seed>...] ...        e.g.  0/0  0.2/1  0.2/0+1+2+3"""

import logging
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
import noise_place as N
from final import Natural, movement, moving
from kit import DEV, ROOT, Scorer, fk_model, save, split
from slp.registry import get_method
from slp.tracking.run import RunContext

c, experiment, v, *starts = sys.argv[1:]
logging.basicConfig(level=logging.INFO, format="%(message)s")
run = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/signs.json"), key=lambda q: q.stat().st_mtime).parent
cfg = yaml.safe_load((run / "config.yaml").read_text())
new = yaml.safe_load(Path("methods/plan_render_refine/config.yaml").read_text())["method"]
cfg["method"] = new | cfg["method"] | dict(refiner=new["refiner"] | dict(kind="sample", folds=0, own=1.0), decode=new["decode"])
out = Path("/dev/shm/noise_place")
out.mkdir(exist_ok=True)
m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("start_test")))
m.load(run / "checkpoints")
va, S, cpu = split(c), Scorer(c), fk_model("cpu")
gt = [np.asarray(t, np.float32) for t in va.targets]
natural, ref = Natural(c, cpu, gt), {i: movement(cpu, x) for i, x in enumerate(gt)}
texts = [x["text"] for x in va.inputs]
frames, plans = m.length(m.words.summary(texts)), m._plans(texts)
q = dict(k.split("=") for k in v.split(",") if "=" in k)
z = torch.load(ROOT / "ckpt" / f"{c}_noise[{v}].pt", map_location=DEV, weights_only=False)
net = N.Flow(N.PARTS[q.get("parts", "all")], 0, 384, 6, window=16).to(DEV).eval()
net.load_state_dict(z["net"])
made = {}


def draw(s, seed):
    if (s, seed) not in made:
        m._decode = N.decoder(m, net, "carry", s, z["sigma"])
        with torch.no_grad():
            made[s, seed] = m._generate(plans, texts, frames, m.hparams["decode"] | dict(tau=1.0, lift=1, seed=seed))
    return made[s, seed]


U = [*range(30), *range(120, 133)]
sig = z["sigma"].cpu().numpy()[U]
for a in starts:
    s, seeds = a.split("/")
    d = [draw(float(s), int(k)) for k in seeds.split("+")]
    y = [np.mean(p, 0).astype(np.float32) for p in zip(*d)]
    tag = f"{c}_noise[{v}] start {a.replace('/', ' ')}"
    if len(d) > 1:
        print("  spread between draws (mean square in units of the residual):", round(float(np.mean([(np.var([p[:, U] for p in g], 0, ddof=1) / sig**2).mean() for g in zip(*d)])), 4), flush=True)
    S(tag, y)
    save(tag, y)
    print("      ", {k: round(float(b), 3) for k, b in (natural(range(len(y)), y) | moving(cpu, dict(enumerate(y)), ref)).items()}, flush=True)
