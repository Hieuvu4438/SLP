"""Fit an early or late clean-endpoint adapter on frozen V3 rollout states."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.pilot_v3_latent_readout import bounded, select
from configs.experiments.morae_slp.probe_v3_caption_time import TIMES, token_data
from configs.experiments.morae_slp.probe_v3_latent_headroom import average_per_clip
from configs.experiments.morae_slp.probe_wrist_hand_factorial import matched_reference
from methods.morae_slp.data import valid_frames, with_velocity
from methods.morae_slp.flow import to_target, to_velocity
from methods.morae_slp.jepa import frame_features
from methods.morae_slp.method import Method
from methods.morae_slp.stages import load_space
from methods.morae_slp.text import masked_pool
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.tracking.run import RunContext

STUDIED = (0, 3)


class CueAdapter(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.inp = nn.Linear(2 * dims, 128)
        self.text = nn.Linear(1024, 128)
        self.block = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
        self.out = nn.Linear(128, dims)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, z, text, keep):
        h = self.inp(torch.cat((x, z), dim=-1)) + self.text(text)[:, None, :]
        h = h * keep[..., None]
        h = (self.block(h.transpose(1, 2)).transpose(1, 2) + h) * keep[..., None]
        return bounded(self.out(h) * keep[..., None], keep, .30)


@torch.inference_mode()
def roll(model, data, rows, ids, adapter=None, edit_step=None):
    feat, masks, langs, frames = data
    device = model.device
    lens = frames[ids].tolist()
    lengths = torch.tensor(lens, device=device)
    keep = valid_frames(lengths, max(lens))
    keys = [f"{int(langs[i])}/{rows[i]['name']}" for i in ids]
    x = model._noise(keys, lens) * model.sampler["temperature"]
    txt = masked_pool(feat[ids].float(), masks[ids])
    with precision_context(device, model.precision):
        cond = model.gen.dit.condition(feat[ids], masks[ids], langs[ids],
                                      torch.zeros(len(ids), device=device, dtype=torch.bool))
    trace = {}
    for step in range(5):
        time = x.new_full((len(x),), TIMES[step])
        with precision_context(device, model.precision):
            raw = model.gen.dit(x, time, keep, cond).float()
        z = to_target(raw, x, time, model.prediction)
        if adapter is None and step in STUDIED:
            trace[step] = [
                (a[:n].cpu().numpy().copy(), b[:n].cpu().numpy().copy())
                for a, b, n in zip(x, z, lens, strict=True)
            ]
        velocity = to_velocity(raw, x, time, model.prediction)
        if adapter is not None and step == edit_step:
            update = adapter(x, z, txt, keep)
            velocity = velocity + update / (1 - time[:, None, None])
        x = (x + (TIMES[step + 1] - TIMES[step]) * velocity) * keep[..., None]
    poses = model.space.decode_flow(x.float(), lengths).cpu().numpy()
    return [x[:n].copy() for x, n in zip(poses, lens, strict=True)], trace


def data_in_chunks(model, rows, chunk=96):
    parts = [token_data(model, rows[s:s + chunk]) for s in range(0, len(rows), chunk)]
    max_tokens = max(x[0].shape[1] for x in parts)
    pad = nn.functional.pad
    hidden = torch.cat([pad(h, (0, 0, 0, max_tokens - h.shape[1]))
                        for h, _, _, _ in parts])
    mask = torch.cat([pad(v, (0, max_tokens - v.shape[1])) for _, v, _, _ in parts])
    return hidden, mask, torch.cat([x[2] for x in parts]), np.concatenate([x[3] for x in parts])


def make_fit_cache(model, fit, target, data):
    states = {k: [] for k in STUDIED}
    refs = []
    for start in range(0, len(fit), 20):
        ids = np.arange(start, min(len(fit), start + 20))
        base, trace = roll(model, data, fit, ids)
        for t in STUDIED:
            states[t].extend(trace[t])
        refs.extend(matched_reference(p, target[i]).astype(np.float32)
                    for p, i in zip(base, ids, strict=True))
    txt = masked_pool(data[0].float(), data[1])
    return states, refs, txt


@torch.no_grad()
def extract_hand_teacher(space, target, lengths, keep):
    """Isolate the frozen teacher feature change that depends on wrists and fingers."""
    masked = target.clone()
    masked[..., 24:120] = 0.
    present = space.features(target * keep[..., None], lengths)
    absent = space.features(masked * keep[..., None], lengths)
    return present - absent


def fit_adapter(model, teacher, cache, step, family, updates):
    torch.manual_seed(330)
    device = model.device
    layer = CueAdapter(model.space.latent_dim).to(device)
    opt = torch.optim.AdamW(layer.parameters(), lr=6e-4)
    rng = np.random.default_rng(330)
    state, refs, txt = cache
    for i in range(updates):
        ids = rng.choice(len(refs), size=12, replace=False)
        x, z = [pad_sequence([torch.from_numpy(state[step][k][channel]) for k in ids],
                             batch_first=True).to(device) for channel in range(2)]
        target = pad_sequence([torch.from_numpy(refs[j]) for j in ids],
                              batch_first=True).to(device)
        lengths = torch.tensor([len(refs[j]) for j in ids], device=device)
        keep = valid_frames(lengths, x.shape[1])
        delta = layer(x, z, txt[ids], keep)
        decoder = model.space
        candidate = decoder.decode_flow(z + delta, lengths)
        error = (candidate - target).square()
        hand = .4 * average_per_clip(error[..., 24:30], keep)
        hand += .6 * average_per_clip(error[..., 30:120], keep)
        proximal = average_per_clip(error[..., 12:24], keep)
        cue = 0.
        if family == "jepa":
            # Teacher prediction of the endpoint is a training-only auxiliary.
            # The original space.features uses no-grad for a frozen encoder.
            with torch.no_grad():
                target_cue = extract_hand_teacher(teacher, target, lengths, keep)
                erased = candidate.detach().clone()
                erased[..., 24:120] = 0.
                control = teacher.features(erased, lengths)
            u = (with_velocity(candidate, lengths) if teacher.input_velocity else
                 candidate * keep[..., None])
            with precision_context(device, model.precision):
                _, h = teacher.encoder(u, keep)
            diff = frame_features(h, teacher.feature_layers) - control
            cue = .3 * average_per_clip((diff - target_cue).square(), keep)
        loss = (hand + .4 * proximal + cue + .1 * average_per_clip(delta.square(), keep)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 400 == 0 or i + 1 == updates:
            print(family, step, (i + 1), float(loss.detach().cpu()), flush=True)
    return layer.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperature", required=True, type=float)
    parser.add_argument("--clips", type=int, default=72)
    parser.add_argument("--fit-clips", type=int, default=1800)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--arms", nargs="+", choices=("early", "late", "early_jepa"),
                        default=["early", "late", "early_jepa"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(args.run / "config.yaml")
    train, dev = [load_sign_smplx_split(cfg, s) for s in ("train", "val")]
    rows, ref = select(dev, args.clips, 303)
    fit, fit_ref = select(train, args.fit_clips, 323)
    cfg["method"]["sampler"].update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                                    temperature=args.temperature, decoder="mean")
    cfg["method"]["export_predictions"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    model = Method(cfg, RunContext(args.output, 0, logging.getLogger("cue_bridge")))
    model.load_checkpoint(args.run / "checkpoints/model.pt")
    model.gen.eval().requires_grad_(False)
    fit_data = data_in_chunks(model, fit)
    val_data = token_data(model, rows)
    cache = make_fit_cache(model, fit, fit_ref, fit_data)
    del fit_data
    print("prepared", len(fit), "train trajectories", flush=True)
    teacher = None
    if "early_jepa" in args.arms:
        teacher, _ = load_space(args.run / "checkpoints/ae.pt", model.device)
        if teacher.kind != "jepa":
            raise ValueError("Expected a Sign-JEPA teacher checkpoint")

    def run_val(adapter, step):
        poses = []
        for start in range(0, len(rows), 12):
            ids = np.arange(start, min(len(rows), start + 12))
            batch, _ = roll(model, val_data, rows, ids, adapter, step)
            poses.extend(batch)
        return poses

    result = {"split": "val", "n": len(rows), "fit": len(fit),
              "source": "frozen V3 replay trained on its own official train split",
              "nfe": 5, "seed": 0, "arms": {}}
    baseline = None
    for arm in ["base", *args.arms]:
        step, family = (3 if arm == "late" else 0), ("jepa" if arm.endswith("jepa") else "geo")
        adapter = None if arm == "base" else fit_adapter(model, teacher, cache, step, family,
                                                         args.updates)
        poses = run_val(adapter, step)
        rowscores, dynamics = evaluate(poses, ref)
        stats = {"metrics": {k: float(x.mean()) for k, x in rowscores.items()} | dynamics}
        if arm == "base":
            baseline = rowscores
        else:
            delta = np.stack([v - baseline[k] for k, v in rowscores.items()], axis=1)
            stats["delta_from_baseline"] = paired_intervals(delta, rows)
            stats["columns"] = list(rowscores)
        result["arms"][arm] = stats
        here = args.output / arm
        here.mkdir(exist_ok=True)
        np.savez_compressed(here / "generation.npz",
                            **{r["name"]: p for r, p in zip(rows, poses, strict=True)})
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(arm, stats["metrics"], flush=True)


if __name__ == "__main__":
    main()
