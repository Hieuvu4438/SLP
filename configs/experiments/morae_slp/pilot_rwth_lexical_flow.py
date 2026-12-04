"""Measure how much a local flow can use oracle or text-predicted lexical information."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_rwth_lexical_plan import logits_of
from configs.experiments.morae_slp.pilot_rwth_lexical_plan import train as fit_planner
from configs.experiments.morae_slp.pilot_rwth_masked_targets import (
    TextPoseContext,
    forward,
    lexical_trials,
    partitions,
    score,
    stats,
)
from configs.experiments.morae_slp.probe_rwth_masked_prediction import TARGET_FRAMES
from methods.morae_slp.data import POSE_DIM
from methods.morae_slp.flow import integrate, training_pair

NFE = 5
SEEDS = (1043, 1709)


class WindowFlow(nn.Module):
    def __init__(self, text_width, classes, width=160):
        super().__init__()
        self.encoder = TextPoseContext(text_width, width)
        self.lexical = nn.Linear(classes, width, bias=False)
        self.motion = nn.Linear(POSE_DIM, width)
        self.time = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.phase = nn.Parameter(torch.randn(TARGET_FRAMES, width) * .02)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=2 * width, dropout=0.,
                                       activation="gelu", batch_first=True, norm_first=True),
            num_layers=3, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        self.out = nn.Linear(width, POSE_DIM)
        self.register_buffer("frequencies", torch.arange(1., 9.) * torch.pi)

    def condition(self, *inputs):
        return self.encoder(*inputs)

    def forward(self, state, time, context, plan):
        factors = time[:, None] * self.frequencies
        tick = self.time(torch.cat((factors.cos(), factors.sin()), dim=-1))
        conditioning = context + self.lexical(plan) + tick
        x = self.motion(state) + self.phase[None] + conditioning[:, None]
        return self.out(self.layers(x))


def fit_flow(bank, fit, labels, classes, use_plan, steps):
    torch.manual_seed(738)
    device = bank["pose"].device
    model = WindowFlow(bank["text"].shape[-1], classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=.02)
    batch_rng = torch.Generator(device=device).manual_seed(651)
    plan_rng = torch.Generator(device=device).manual_seed(349)
    for k in range(steps):
        ix = fit[torch.randint(len(fit), (64,), device=device, generator=batch_rng)]
        target = bank["pose"][ix]
        keep = torch.ones_like(ix, dtype=torch.bool)
        noise = torch.randn(target.shape, device=device, generator=batch_rng)
        time = torch.rand(len(ix), device=device, generator=batch_rng)
        state, velocity = training_pair(target, noise, time)
        p = F.one_hot(labels[ix], classes).float()
        if use_plan:
            keep_plan, smooth = torch.rand((2, len(ix), 1), device=device, generator=plan_rng)
            # Train both null and partially uncertain inputs at the same endpoints.
            weight = .5 + smooth / 2
            alternative = torch.randint(classes, (len(ix),), device=device, generator=plan_rng)
            p = p * weight + F.one_hot(alternative, classes) * (1 - weight)
            p = p * (keep_plan > .2)
        else:
            p.zero_()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            cond = forward(model.condition, bank, ix, keep, keep)
            v = model(state, time, cond, p).float()
        loss = F.mse_loss(v, velocity)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if (k + 1) % 500 == 0 or k + 1 == steps:
            print("flow", use_plan, k + 1, round(float(loss.detach()), 5), flush=True)
    return model.eval()


@torch.no_grad()
def generate(model, bank, ids, plan, noise):
    device = noise.device
    parts = []
    for start in range(0, len(ids), 64):
        here = slice(start, start + 64)
        keep = torch.ones_like(ids[here], dtype=torch.bool)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            features = forward(model.condition, bank, ids[here], keep, keep)
            sample = integrate(lambda z, t: model(z, t, features, plan[here]).float(),
                               noise[here], NFE, "euler")
        parts.append(sample)
    return torch.cat(parts)


def evaluate(output, cohorts, poses, prototypes, rows):
    grouped = defaultdict(list)
    for i, predicted in zip(cohorts, output, strict=True):
        grouped[rows[i]["name"]].append(score(predicted, prototypes[i], poses[i]))
    return {"metrics": stats(grouped), "by_clip": grouped}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=(0, 1), required=True)
    p.add_argument("--steps", type=int, default=2500)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stored = torch.load(args.cache, map_location="cpu", weights_only=True)
    rows, texts = stored["rows"], stored["captions"]
    fit, held, signers = partitions(rows, texts, stored["clips"].tolist(), args.fold)
    trials = lexical_trials(rows, fit, held)
    freq = Counter(rows[i]["word"] for i in fit)
    vocab = {g: i for i, g in enumerate(sorted(g for g, n in freq.items() if n >= 5))}
    labels = torch.tensor([vocab.get(r["word"], -1) for r in rows], device=device)
    fit = torch.tensor([i for i in fit if rows[i]["word"] in vocab], device=device)
    bank = {k: stored[k].to(device) for k in ("pose", "context", "clips", "text", "valid")}
    bank["ord"] = torch.tensor([r["ordinal"] for r in rows], device=device)
    del stored
    ids = torch.tensor(list(trials), device=device)
    if not len(ids):
        raise ValueError("No held-out lexical trials")
    prototypes = {i: bank["pose"][v].mean(1) for i, v in trials.items()}
    planner = fit_planner(bank, fit, labels, len(vocab), None, 1600)
    text_logits = logits_of(planner, bank, ids, "text_only")
    posterior = text_logits.softmax(-1)
    best = F.one_hot(text_logits.argmax(-1), len(vocab)).float()
    known = F.one_hot(labels[ids], len(vocab)).float()
    null = torch.zeros_like(posterior)
    permutations = torch.roll(posterior, len(posterior) // 2, dims=0)
    result = {"held_out_signers": signers, "trials": len(trials), "steps": args.steps,
              "plan_full_top1": text_logits.argmax(-1).eq(labels[ids]).float().mean().item(),
              "source": "unit Gaussian", "nfe": NFE, "seeds": SEEDS, "arms": {}}
    for trains_with_plan in (False, True):
        model = fit_flow(bank, fit, labels, len(vocab), trains_with_plan, args.steps)
        conditions = {"direct_flow": null}
        if trains_with_plan:
            conditions = {"trained_plan_null": null, "text_posterior": posterior,
                          "text_argmax": best, "permuted_posterior": permutations,
                          "oracle_label": known}
        for name, plan in conditions.items():
            result["arms"][name] = {}
            for seed in SEEDS:
                rng = torch.Generator(device=device).manual_seed(seed)
                noise = torch.randn(bank["pose"][ids].shape, device=device, generator=rng)
                output = generate(model, bank, ids, plan, noise)
                result["arms"][name][str(seed)] = evaluate(
                    output, trials, bank["pose"], prototypes, rows
                )
            print(name, {k: v["metrics"] for k, v in result["arms"][name].items()}, flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
