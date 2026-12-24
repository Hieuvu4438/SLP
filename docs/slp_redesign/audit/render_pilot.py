"""One more renderer on the names and plans of a finished run, with the weights averaged over short and long windows. (GPU pilot)

Questions: does a long average of the weights give in one network what the mean of several networks gives, and is an early
state of the same network a useful guide (autoguidance)?
usage: render_pilot.py <corpus> <experiment> <variant>      variant = comma-separated sched=cos|flat, seed=<n>, steps=<n>, drop=<p>,
init=<experiment>: start from the renderer of a run on another corpus (its signs and signers stay behind)
Writes ckpt/render_<corpus>[<variant>].pt = {(step, window): weights}; evaluate with nets_eval.py.
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from kit import ROOT, split
from redecode import config
from torch.nn import functional as F

from methods.plan_render_refine.clips import buckets
from methods.plan_render_refine.layers import ema_update
from methods.plan_render_refine.losses import render_losses
from slp.registry import get_method
from slp.tracking.run import RunContext

WINDOWS = (0.998, 0.9995)


def carry(net, experiment):
    """weights of a renderer trained on another corpus: all but the names of signs and signers and the hand-shape scores"""
    f = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/checkpoints/model.pt"), key=lambda q: q.stat().st_mtime)
    old, new, same, part = torch.load(f, map_location="cpu", weights_only=False)["renderer"], net.state_dict(), 0, []
    for k, v in new.items():
        if k in ("emb.weight", "sig.weight"):
            v[-1] = old[k][-1]  # unknown sign, hidden signer
        elif k in old and old[k].shape == v.shape:
            v.copy_(old[k])
            same += v.numel()
        elif k.startswith("post.3"):
            n = min(len(v), len(old[k]), 159)  # pose, states of the hands, rest poses
            v[:n] = old[k][:n].to(v)
            part.append(f"{k} {n}")
    net.load_state_dict(new)
    print(f"{f}: {same / sum(v.numel() for v in new.values()):.0%} of the weights carried over, in part: {part}", flush=True)


def main(c, experiment, variant):
    q = dict(sched="cos", seed="1", steps="4000", drop="", init="") | dict(k.split("=") for k in variant.split(","))
    run = max(Path("outputs/runs", experiment, "plan_render_refine").glob("seed*/checkpoints/model.pt"), key=lambda f: f.stat().st_mtime).parents[1]
    out = Path("/dev/shm/render_pilot")
    out.mkdir(exist_ok=True)
    m = get_method("plan_render_refine")(config(run), RunContext(out, 0, logging.getLogger("render_pilot")))
    m.load(run / "checkpoints")
    if q["drop"]:
        m.hparams["renderer"]["dropout"] = float(q["drop"])
    clips, unseen = m._finished(split(c, "train"), run)
    torch.manual_seed(int(q["seed"]))
    hp, rng, steps = m.hparams["renderer"], np.random.default_rng(int(q["seed"])), int(q["steps"])
    net, emas = m._network(), [m._network() for _ in WINDOWS]
    if q["init"]:
        carry(net, q["init"])
    for e in emas:
        e.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), hp["lr"], betas=(0.9, 0.99), weight_decay=0.01)
    marks, kept, seen, t0 = {250, 500, *range(1000, steps + 1, 1000)}, {}, [], time.time()
    hide = m.hparams["names"]["hide"] if net.has_words else hp["hide_sign"]
    print(run, variant, "|", len(clips.keep), "clips", flush=True)
    for it, ids in zip(range(1, steps + 1), buckets(clips, hp["batch"], rng)):
        B, g, p, item, s, use, a, e = m._inputs(net, clips, unseen, ids, rng, hp["predicted_plans"], hide, hp["hide_signer"])
        with m._amp():
            memory, meaning = m._read(net, B["texts"], B["names"], B["frames"], hp["hide_word"])
            h, ld = net.encode(g, p, item, s, meaning)
            y, shape = net.split(net(h, *m._time_line(ld, item, B, use, a, e), s, memory))
        L = render_losses(m._joints, y, B, m.flat, shape)
        real = (item & ~use[:, None]).float()
        L["duration"] = (F.smooth_l1_loss(ld.float(), (e - a).clamp_min(1).float().log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
        for o in opt.param_groups:
            o["lr"] = hp["lr"] * min(1, it / hp["warmup"]) * (0.5 * (1 + np.cos(np.pi * it / steps)) + 1e-3 if q["sched"] == "cos" else 1)
        opt.zero_grad(set_to_none=True)
        sum(hp["weights"][k] * v for k, v in L.items()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        for z, top in zip(emas, WINDOWS):
            ema_update(z, net, it, top)
        seen.append(torch.stack([v.detach() for v in L.values()]))
        if it % 250 == 0:
            print(f"step {it}, {(time.time() - t0) / 60:.0f} min", dict(zip(L, torch.stack(seen).mean(0).cpu().numpy().round(3).tolist())), flush=True)
            seen = []
        if it in marks:
            for z, top in zip(emas, WINDOWS):
                if top == WINDOWS[0] or it >= 1000:
                    kept[it, top] = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in z.state_dict().items()}
    torch.save(kept, ROOT / "ckpt" / f"render_{c}[{variant}].pt")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(*sys.argv[1:])
