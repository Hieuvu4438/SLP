"""Does a compact renderer gain from being told which words of a sentence were signed in the clip? (GPU, one network)

The renderer of plan_render_refine is trained again on the signs and windows of its finished run, same seed, same steps. Only the
number that comes with every sign changes: not 1, but how clearly the sign is seen in this clip (z of slp.planning.evidence, measured
by networks that have not seen the clip). A new sentence asks for signs as clear as they are where they are signed at all.

usage: compact_evidence.py <corpus> [told | plain | stored] [style=stats | none] [steps=<n>] [limit=<n>] [carry] [use] [ways=<way>/<way>...]
  told   with evidence          plain   as before (control), trained again          stored   the same control: the first finished network
  style  what the network is told in training about the way a clip is signed. Without it: the name of the signer, and a new sentence is the
         mean over all signers, stretched to their amplitude. stats: the clip's own mean posture, amplitude and speed, and a new sentence
         asks for the average of them, one rendering (`_u`: asks for nothing). none: nothing
  use    no training: the networks of the finished test with these words
  ways   other decodings instead of the usual ones, each a list like shape:0,cut:none (keys of `decode`), without transport unless it is trained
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
from methods.plan_render_refine.renderer import ARM
from slp.tracking.run import RunContext

c, kind = sys.argv[1], next((k for k in ("plain", "stored") if k in sys.argv), "told")
opt = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
limit = int(opt["limit"]) if "limit" in opt else None
style = opt.get("style")


def share(z):
    """evidence -> (0, 1], even steps between "another sign is here" and "as clear as it gets" """
    return ((z + 2) / 8).clamp(0.02, 1.0)


class Style(torch.nn.Module):
    """in place of the table of signers: the numbers of a clip [B,m] and whether they are told; an index 0 asks for the average way to
    sign, any other for nothing"""

    def __init__(self, m: int, d: int):
        super().__init__()
        self.m, self.net = m, torch.nn.Sequential(torch.nn.Linear(m + 1, d), torch.nn.GELU(), torch.nn.Linear(d, d))

    def forward(self, s):
        if not s.is_floating_point():
            s = torch.nn.functional.pad((s == 0).float()[:, None], (self.m, 0))
        return self.net(s)


@torch.no_grad()
def manner(clips, parts: int = 8):
    """how every training clip is signed, whatever it says: principal components of the mean pose of trunk and arms (an arm only while its
    hand is seen), and log amplitude and speed of the arms -> [clips, parts + 2], mean 0, variance 1"""
    M, A = [], []
    for a, b in zip(clips.off[:-1], clips.off[1:]):
        k = max(1, (b - a) // 10)
        x, ok = clips.x[a + k : b - k, :30], clips.ok[a + k : b - k].float()
        w = torch.ones_like(x)
        for side, ch in enumerate(M_ARM):
            w[:, ch] = ok[:, side, None]
        n = w.sum(0)
        m = (x * w).sum(0) / n.clamp_min(1)
        far = (((x - m) ** 2 * w).sum(0) / n.clamp_min(1))[ARMS].sum() / (n[ARMS] >= 5).sum().clamp_min(1)
        v = w[1:] * w[:-1]
        fast = ((x[1:] - x[:-1]).abs() * v).sum(0)[ARMS].sum() / v[:, ARMS].sum().clamp_min(1)
        M.append(torch.where(n >= 5, m, torch.nan))
        A.append(torch.stack((far.sqrt(), fast)).clamp_min(1e-3).log())
    M, A = torch.stack(M), torch.stack(A)
    M = torch.where(M.isnan(), M.nanmean(0), M)
    M = M - M.mean(0)
    u, s, _ = torch.linalg.svd(M, full_matrices=False)
    out = torch.cat((u[:, :parts], A), 1)
    print(f"manner of signing: {parts} components keep {float((s[:parts] ** 2).sum() / (s**2).sum()):.0%} of the mean postures", flush=True)
    return (out - out.mean(0)) / out.std(0)


M_ARM = [torch.tensor(u) for u in ARM]
ARMS = torch.cat(M_ARM)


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
        if style == "stats":
            self.manner = manner(clips)
            clips.signers, clips.share, clips.signer = ["average"], np.ones(1), torch.zeros_like(clips.signer)
        return rows, clips

    def _network(self, refine=False):
        net = super()._network(refine)
        if self.manner is not None and not refine:  # the networks of the finished run have a table of signers
            net.sig = Style(self.width_of_manner, net.d).to(self.dev)
        return net

    width_of_manner, manner = 10, None

    def _inputs(self, net, clips, *a, **kw):
        ids = a[1] if len(a) > 1 else kw["ids"]
        B, g, p, item, s, use, a0, e0 = super()._inputs(net, clips, *a, **kw)
        if style == "stats":
            s = torch.nn.functional.pad(self.manner[torch.as_tensor(ids, device=self.dev)], (0, 1), value=1.0) * (s != net.hidden)[:, None]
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
kind_of = kind + (f"_{style}" if style else "")
name = f"{c}_{kind_of}" + ("" if limit is None else "_smoke")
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
if style == "none":
    h["signer_labels"] = False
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
if "use" in sys.argv:
    m.manner = True if style == "stats" else None
    if (out / "start" / "plans.json").exists() and not (out / "plans.json").exists():
        (out / "plans.json").symlink_to((out / "start" / "plans.json").resolve())
    m.load(out / "checkpoints")
else:
    m.fit(tr, va)
if kind == "stored":
    m.more = []
elif "use" not in sys.argv:
    m.save()
S, texts = kit.Scorer(c), [x["text"] for x in va.inputs]
plans, frames = m._plans(texts), m.length(m.words.summary(texts))
if (out / "start" / "plans.json").exists():  # the clip lengths of the finished run
    rows = {r["name"]: r for r in json.loads((out / "start" / "plans.json").read_text())}
    if all(x["name"] in rows for x in va.inputs):
        frames = [rows[x["name"]]["frames"] for x in va.inputs]
ways = {"_x": dict(refine_steps=0)} | ({"_u_x": dict(refine_steps=0, signer="hidden")} if style == "stats" else {}) | ({"": {}} if h["refiner"]["steps"] else {})
if "ways" in opt:
    value = {"none": None, "true": True, "false": False}
    ways = {}
    for w in opt["ways"].split("/"):
        how = dict(q.split(":") for q in w.split(","))
        ways["_" + w.replace(":", "").replace(",", "_") + ("_x" if not m.refiner else "")] = {k: value.get(v, v) if not v.replace(".", "").isdigit() else float(v) for k, v in how.items()} | (dict(refine_steps=0) if not m.refiner else {})
for tag, how in ways.items():
    y = m._generate(plans, texts, frames, m.hparams["decode"] | how)
    this = f"compact_{kind_of}{tag}" + ("" if limit is None else "_smoke")
    np.savez(f"outputs/caf_improve/pred/{c}_{this}.npz", **{str(i): v for i, v in enumerate(y)})
    S(this, y)
