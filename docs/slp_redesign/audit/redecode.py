"""Other decodings of an official run (scripts/run.py) without training again: stored networks and stored plans. (GPU, validation)

usage: redecode.py <corpus> <experiment> <setting> [<setting> ...]
A setting is a comma-separated list, for example  refine_steps=0  or  tau=1,refine_steps=6  or  signer:
  <key>=<value>  any key of `decode` in the config; a list is written with plus signs: slow=0.5+0+0
  tau_hand=<value>  another noise for the finger joints (refiner that samples)
  signer         every clip in the style of its own signer (second protocol: text + signer)
  someone        every clip in the style of one training signer, drawn by the share of the training clips (text only)
  length         true clip lengths; length=<system> takes the clip lengths of another stored output, e.g. length=MaDiS
  swap           the plan of another sentence with as many signs (control: does the score come from the content?)
  words          the content words of the sentence as plan instead of the planner's names
  nets=<k>       only the first k renderers
  refiner=<step> the refiner after so many training steps (train.py --snapshots)
  fast=<Hz>      the starting noise of a flow that samples without its part below this frequency
  lift=<k>, way=<w>   the decoding before slow and fast movement were separated (lifting.py): movement of trunk + arms, jaw,
                 expression times k; share w of the way to the transported motion
Any other word is only a label, e.g.  2nd,tau=0.5
Writes pred/<corpus>_<experiment>[<setting>].npz and one line of scores per setting, first for the run itself.
"""

import json
import logging
import sys
from pathlib import Path

import lifting
import numpy as np
import torch
import yaml
from kit import Scorer, save, split
from parts import outputs
from signer_text import val_signers

import methods.plan_render_refine.method as M
from slp.registry import get_method
from slp.tracking.run import RunContext


def without_slow(sample, hz):
    """`sample` with noise that has nothing below `hz`"""

    def randn(shape, **kw):
        e = torch.randn(shape, **kw)
        f = torch.fft.rfft(e, dim=1)
        f[:, torch.fft.rfftfreq(shape[1], 1 / 25, device=f.device) < hz] = 0
        return torch.fft.irfft(f, n=shape[1], dim=1)

    return lambda *a, **kw: sample(*a, **kw, randn=randn)


def config(run):
    """the networks of a run with today's decoding, as in a run with `method.trained`; the first runs had a flow that samples and keep their own"""
    cfg, new = (yaml.safe_load(Path(f).read_text()) for f in (run / "config.yaml", "methods/plan_render_refine/config.yaml"))
    m, today = new["method"] | cfg["method"], new["method"]["decode"]
    old = "kind" not in m["refiner"]
    m["refiner"] = (dict(kind="sample", start=1.0) if old else {}) | m["refiner"]
    m["renderer"] = dict(average=0) | m["renderer"]
    if other := {k: (m["decode"].get(k), v) for k, v in today.items() if m["decode"].get(k) != v}:
        print("decoding (this run, today):", other, flush=True)
    m["decode"] = today | dict(slow=0, meet=None, fade=0) | m["decode"] if old else today
    if m["decode"]["tau"] == "auto":
        m["decode"]["tau"] = torch.load(run / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)["tau"]
    return cfg | dict(method=m)


def value(v):
    return [float(z) for z in v.split("+")] if "+" in v else yaml.safe_load(v)


def newest(experiment):
    return max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/predictions.npz"), key=lambda q: q.stat().st_mtime).parent


def swapped(plans, rng):
    """plans moved to other sentences with the same number of signs, as far as there are any"""
    out, n = list(plans), np.array([len(g) for g, _ in plans])
    for k in np.unique(n):
        q = np.flatnonzero(n == k)
        o = q[rng.permutation(len(q))]
        for a, b in zip(o, np.roll(o, 1)):
            out[a] = plans[b]
    return out


def main(c, experiment, *settings):
    run = newest(experiment)
    cfg = config(run)
    out = Path("/dev/shm/redecode")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("redecode")))
    m.load(run / "checkpoints")
    va, S, plain, decode, more = split(c), Scorer(c), M.sample, m._decode, m.more
    rows = {r["name"]: r for r in json.loads((run / "plans.json").read_text())}
    stored = [(rows[x["name"]]["signs"], rows[x["name"]]["p"]) for x in va.inputs]
    base = m.hparams["decode"]
    print(run, "|", m.plan, "|", len(m.vocab), "signs |", len(m.signers), "signers", flush=True)
    z = np.load(run / "predictions.npz")
    y = [z[x["name"].replace("/", "__")] for x in va.inputs]
    S(experiment, y)
    save(f"{c}_{experiment}", y)
    for s in settings:
        keys = [k for k in s.split(",") if "=" not in k]
        extra = dict(q.split("=") for q in s.split(",") if "=" in q)
        frames = [len(x) for x in va.targets]
        if "length" in extra:
            keys, other = [*keys, "length"], outputs(c, extra.pop("length"), va)
            frames = [len(other[i]) if i in other else n for i, n in enumerate(frames)]
        fingers = extra.pop("tau_hand", None)
        m.more = more[: int(extra.pop("nets", 99)) - 1]
        if "refiner" in extra:
            m.refiner.load_state_dict(torch.load(f"outputs/slp_redesign/ckpt/{experiment}_refiner{extra.pop('refiner')}.pt", map_location=m.dev))
        M.sample = without_slow(plain, float(extra.pop("fast"))) if "fast" in extra else plain
        hp = m.hparams["decode"] = base | {k: value(v) for k, v in extra.items()}
        m._decode = decode
        if {"lift", "way"} & set(extra):
            m._decode = lifting.decoder(m, hp.get("lift", 1))
        if fingers:
            hp["tau"] = torch.full((133,), float(hp["tau"]), device=m.dev)
            hp["tau"][30:120] = float(fingers)
        plans = stored
        if "swap" in keys:
            plans = swapped(stored, np.random.default_rng(0))
        if "words" in keys:
            from methods.plan_render_refine.content import content_words

            plans = [(w or [""], [1.0] * max(1, len(w))) for w in (content_words(x["text"], m.lang) for x in va.inputs)]
        who = ["share"] * len(plans)
        if "signer" in keys:
            known = {str(k).lstrip("0"): k for k in m.signers}
            who = [known.get(str(k).lstrip("0"), "hidden") for k in val_signers(c, [x["name"] for x in va.inputs])]
        if "someone" in keys:
            share = np.asarray(m.share, float)
            who = [m.signers[k] for k in np.random.default_rng(0).choice(len(share), len(plans), p=share / share.sum())]
        y = [None] * len(plans)
        for w in sorted(set(who)):
            ids = [i for i, v in enumerate(who) if v == w]
            if who[0] != "share":
                m.hparams["decode"]["signer"] = w
            m._plans = lambda texts, ids=ids: [plans[i] for i in ids]
            if "length" in keys:
                m.length = lambda x, ids=ids: [frames[i] for i in ids]
            for i, x in zip(ids, m.predict([va.inputs[i] for i in ids])):
                y[i] = x
        tag = f"{experiment}[{s}]"
        S(tag, y)
        save(f"{c}_{tag}", y)
        if "length" in keys or "refiner=" in s:
            m.load(run / "checkpoints")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(*sys.argv[1:])
