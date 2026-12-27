"""Does a compact renderer gain from being told which words of a sentence were signed in the clip? (GPU, one network)

The renderer of plan_render_refine is trained again on the signs and windows of its finished run, same seed, same steps. Only the
number that comes with every sign changes: not 1, but how clearly the sign is seen in this clip (z of slp.planning.evidence, measured
by networks that have not seen the clip). A new sentence asks for signs as clear as they are where they are signed at all.

usage: compact_evidence.py <corpus> [told | plain | stored] [steps=<n>] [limit=<n>] [carry]
  told   with evidence          plain   as before (control), trained again          stored   the same control: the first finished network
  carry  then two networks for unseen sentences and the transport; without it only the rendering is scored
-> outputs/caf_improve/compact/<corpus>_<told|plain>/, poses in outputs/caf_improve/pred, scores in outputs/slp_redesign/scores.jsonl
"""

import json
import logging
import sys
from pathlib import Path

import kit
import numpy as np
import torch
from redecode import config, newest

import methods.plan_render_refine.method as M
from slp.tracking.run import RunContext

c, kind = sys.argv[1], next((k for k in ("plain", "stored") if k in sys.argv), "told")
opt = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
limit = int(opt["limit"]) if "limit" in opt else None


def share(z):
    """evidence -> (0, 1], even steps between "another sign is here" and "as clear as it gets" """
    return ((z + 2) / 8).clamp(0.02, 1.0)


class Told(M.Method):
    """p of a sign = its evidence in the clip while training; as clear as the name is where it is signed (z > 2) in use"""

    def set_evidence(self, evidence: dict[str, list[float]], signs: dict[str, list]):
        self.evidence, use = evidence, {}
        for n, q in signs.items():
            for (w, *_), z in zip(q, evidence[n], strict=True):
                if z > 2:
                    use.setdefault(w, []).append(z)
        mean = float(np.mean([z for v in use.values() for z in v]))
        self.clear = {w: (sum(v) + 5 * mean) / (len(v) + 5) for w, v in use.items()}
        self.usual = mean
        self.log(f"signs are asked for as clear as where they are signed: z {mean:.2f} on average")

    def _clips(self, train):
        rows, clips = super()._clips(train)
        self.rows = [r["name"] for r in rows]
        return rows, clips

    def _inputs(self, net, clips, *a, **kw):
        ids = a[1] if len(a) > 1 else kw["ids"]
        B, g, p, item, s, use, a0, e0 = super()._inputs(net, clips, *a, **kw)
        z = torch.zeros_like(p)
        for b, i in enumerate(np.asarray(ids).tolist()):
            q = self.evidence[self.rows[i]]
            z[b, 1 : len(q) + 1] = torch.tensor(q, device=p.device)
        inner = item.clone()
        inner[:, 0] = False
        inner[torch.arange(len(p), device=p.device), item.sum(1) - 1] = False
        return B, g, torch.where((p > 0) & inner & ~use[:, None], share(z), p), item, s, use, a0, e0

    def _fill(self, plans, size=0):
        i, p, m = super()._fill(plans, size)
        for b, (g, q) in enumerate(plans):
            for k, (w, v) in enumerate(zip(g, q)):
                if v == 1.0:
                    p[b, k + 1] = share(torch.tensor(self.clear.get(w, self.usual)))
        return i, p, m


run = newest(f"prr_final_{c}") if c != "how2sign" else next(Path("outputs/runs/prr_final_how2sign/plan_render_refine").glob("seed*"))
home = next(p.parent for p in sorted(Path(f"outputs/runs/prr_final_{c}/plan_render_refine").glob("seed*/signs.json"), reverse=True))
net = next(p.parent.parent for p in sorted(Path(f"outputs/runs/prr_final_{c}/plan_render_refine").glob("seed*/checkpoints/model.pt"), reverse=True))
name = f"{c}_{kind}" + ("" if limit is None else "_smoke")
out = Path("outputs/caf_improve/compact") / name
(out / "start").mkdir(parents=True, exist_ok=True)
for f, src in (("checkpoints", net), ("signs.json", home), ("train_plans.json", home), ("plans.json", net)):
    link = out / "start" / f
    link.unlink(missing_ok=True)
    if (src / f).exists():
        link.symlink_to((src / f).resolve())
if not (out / "start" / "train_plans.json").exists():
    (out / "start" / "train_plans.json").write_text("{}")
cfg = config(home)
h = cfg["method"]
h |= dict(trained=str((out / "start").resolve()), again=None if kind == "stored" else "renderer", debug_limit=limit, windows=None, save_planner=False)
h["renderer"] |= dict(nets=1, steps=int(opt.get("steps", h["renderer"]["steps"])))
steps = h["refiner"]["steps"]
h["refiner"]["steps"] = (int(opt.get("carry_steps", steps))) if "carry" in sys.argv else 0
if kind == "told":
    h["decode"]["certain"] = False
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
print(f"{name}: signs of {home}, networks of {net}, {h['renderer']['steps']} steps, transport {h['refiner']['steps']}", flush=True)
torch.manual_seed(0)
m = (Told if kind == "told" else M.Method)(cfg, RunContext(out, 0, logging.getLogger("compact")))
tr, va = kit.split(c, "train"), kit.split(c)
if kind == "told":
    signs = json.loads((out / "start" / "signs.json").read_text())
    if limit:
        keep = {tr.inputs[i]["name"] for i in range(limit)}
        signs = {k: v for k, v in signs.items() if k in keep}
    m.log = print
    m.set_evidence(json.loads(Path(f"outputs/caf_improve/plans/{c}_winx_evidence.json").read_text()), signs)
m.fit(tr, va)
if kind == "stored":
    m.more = []
else:
    m.save()
S, texts = kit.Scorer(c), [x["text"] for x in va.inputs]
plans, frames = m._plans(texts), m.length(m.words.summary(texts))
if (out / "start" / "plans.json").exists():  # the clip lengths of the finished run
    rows = {r["name"]: r for r in json.loads((out / "start" / "plans.json").read_text())}
    if all(x["name"] in rows for x in va.inputs):
        frames = [rows[x["name"]]["frames"] for x in va.inputs]
ways = {"_x": dict(refine_steps=0)} | ({"": {}} if h["refiner"]["steps"] else {})
for tag, how in ways.items():
    y = m._generate(plans, texts, frames, m.hparams["decode"] | how)
    this = f"compact_{kind}{tag}" + ("" if limit is None else "_smoke")
    np.savez(f"outputs/caf_improve/pred/{c}_{this}.npz", **{str(i): v for i, v in enumerate(y)})
    S(this, y)
