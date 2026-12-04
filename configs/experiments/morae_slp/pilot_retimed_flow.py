"""Matched CSL-Daily development pilot for repeat-derived flow paths."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    PARTS,
    PHASE,
    fit_clock,
    interval,
    sample,
    sentence_key,
    signer,
)
from configs.experiments.morae_slp.probe_timing_metric import timing_regret
from methods.morae_slp.dit import LatentDiT
from methods.morae_slp.flow import integrate, training_pair
from methods.morae_slp.retimed_flow import retimed_training_pair
from methods.morae_slp.text import TextEncoder, masked_pool
from methods.morae_slp.timing_loss import relative_timing_loss
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import soke_kinematics, soke_protocol_scores

FAMILIES = {
    "path": ("linear", "reflected", "repeat"),
    "loss": ("linear", "shared_loss", "relative_loss"),
}
TEXT = "third_party/SOKE/deps/mbart-h2s-csl-phoenix"
TOKENS = 32


def prepared_poses(split) -> tuple[np.ndarray, np.ndarray]:
    poses = np.empty((len(split.inputs), FRAMES, 133), dtype=np.float32)
    lengths = np.empty(len(split.inputs), dtype=int)
    for i in range(len(poses)):
        current = split.targets[i]
        lengths[i] = len(current)
        poses[i] = sample(current, np.linspace(0, len(current) - 1, FRAMES))
    return poses, lengths


def training_warps(rows: list[dict], poses: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[sentence_key(row)].append(i)
    arms = poses[:, :, PARTS["arms"]].copy()
    arms -= arms.mean(axis=1, keepdims=True)
    warps = np.tile(PHASE.astype(np.float32), (len(rows), 1))
    for i, row in enumerate(rows):
        candidates = [j for j in groups[sentence_key(row)] if signer(rows[j]) != signer(row)]
        if candidates:
            partner = min(candidates, key=lambda j: (abs(lengths[i] - lengths[j]), j))
            warps[i] = fit_clock(arms[partner], arms[i])
    return warps / PHASE[-1]


@torch.no_grad()
def text_tensors(inputs, model, device, language: int = 1):
    index = {}
    tokens = []
    masks = []
    for row in inputs:
        if row["text"] not in index:
            index[row["text"]] = len(index)
    phrases = list(index)
    for start in range(0, len(phrases), 128):
        batch = phrases[start:start + 128]
        h, mask = model(batch, torch.full((len(batch),), language, dtype=torch.long, device=device))
        pad = TOKENS - h.shape[1]
        tokens.append(torch.nn.functional.pad(h.to(torch.bfloat16), (0, 0, 0, pad)))
        masks.append(torch.nn.functional.pad(mask, (0, pad)))
    ids = torch.tensor([index[row["text"]] for row in inputs], device=device)
    return torch.cat(tokens), torch.cat(masks), ids


def duration_prior(train_text, dev_text, lengths):
    ht, mt, it = train_text
    hv, mv, iv = dev_text
    x = masked_pool(ht.float(), mt)[it]
    y = masked_pool(hv.float(), mv)[iv]
    mean = x.mean(dim=0)
    x, y = x - mean, y - mean
    centered_log_lengths = lengths.log() - lengths.log().mean()
    regularizer = torch.eye(x.shape[1], device=x.device) * (0.02 * len(x))
    weight = torch.linalg.solve(x.T @ x + regularizer, x.T @ centered_log_lengths)
    frames = (y @ weight + lengths.log().mean()).exp()
    return ((frames / 4).round() * 4).long().clamp(40, 400).cpu().numpy()


def fit_model(data, text, warps, mode, seed, updates, batch_size):
    device = data.device
    torch.manual_seed(seed)
    h, mask, text_ids = text
    model = LatentDiT(data.shape[-1], h.shape[-1], width=192, depth=4, heads=6, ff=768,
                      max_frames=FRAMES, dropout=0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    valid = torch.ones(batch_size, FRAMES, dtype=torch.bool, device=device)
    languages = torch.ones(batch_size, dtype=torch.long, device=device)
    drop = torch.zeros(batch_size, dtype=torch.bool, device=device)
    use_amp = device.type == "cuda"
    if mode == "reflected":
        warps = 1 - warps.flip(1)
    for step in range(1, updates + 1):
        idx = torch.randint(len(data), (batch_size,), device=device)
        t = torch.rand(batch_size, device=device)
        target = data[idx]
        noise = torch.randn_like(target)
        if mode in ("repeat", "reflected"):
            state, tangent = retimed_training_pair(target, noise, t, warps[idx])
        else:
            state, tangent = training_pair(target, noise, t)
        tokens = text_ids[idx]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            condition = model.condition(h[tokens].float(), mask[tokens], languages, drop)
            prediction = model(state, t, valid, condition)
        error = prediction.float() - tangent
        loss = error.square().mean()
        if mode in ("relative_loss", "shared_loss"):
            loss += 6 * relative_timing_loss(
                error, state, t, shared_direction=mode == "shared_loss",
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 500 == 0 or step == updates:
            print(f"{mode} seed={seed} step={step} loss={loss.item():.5f}", flush=True)
    return model.eval()


@torch.no_grad()
def generate(model, text, duration, noise, nfe):
    h, mask, ids = text
    result = []
    for start in range(0, len(ids), 64):
        tokens = ids[start:start + 64]
        current = noise[start:start + 64]
        valid = torch.ones(current.shape[:2], device=h.device, dtype=torch.bool)
        langs = torch.ones(len(tokens), device=h.device, dtype=torch.long)
        with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=h.is_cuda):
            cond = model.condition(h[tokens].float(), mask[tokens], langs,
                                   torch.zeros_like(langs, dtype=torch.bool))
            output = integrate(lambda x, t: model(x, t, valid, cond).float(),
                               current, nfe, "euler")
        for clip, n in zip(output.cpu().numpy(), duration[start:start + 64], strict=True):
            result.append(sample(clip, np.linspace(0, FRAMES - 1, n)).astype(np.float32))
    return result


def evaluate(pred, targets, include_timing=False):
    scores = soke_protocol_scores(pred, targets, path_normalized=True)
    metrics = {
        "hand_jpe": (scores["jpe_lhand"] + scores["jpe_rhand"]) / 2,
        "hand_pa": (scores["pa_lhand"] + scores["pa_rhand"]) / 2,
        "body_jpe": scores["jpe_body"],
        "body_pa": scores["pa_body"],
        "body_pa_upper_aligned": scores["pa_body_ua"],
        "hand_per_step_jpe": (scores["jpe_lhand_per_step"] + scores["jpe_rhand_per_step"]) / 2,
    }
    if include_timing:
        readout = []
        for reference, output in zip(targets, pred, strict=True):
            reference = sample(reference, np.linspace(0, len(reference) - 1, FRAMES))
            output = sample(output, np.linspace(0, len(output) - 1, FRAMES))
            readout.append(timing_regret(reference, output))
        metrics["arm_finger_timing_regret"] = np.stack(readout)[:, 2]
    kin, target_kin = soke_kinematics(pred), soke_kinematics(targets)
    ratios = {key: float(values.mean() / target_kin[key].mean())
              for key, values in kin.items()}
    return metrics, ratios


def summary(results, groups, seeds, nfe, arms):
    repeats = defaultdict(list)
    for i, key in enumerate(groups):
        repeats[key].append(i)
    n = len(repeats)
    draws = np.random.default_rng(781).integers(n, size=(5000, n))
    outcomes = {}
    candidate = arms[-1]
    for comparator in arms[:-1]:
        primary = results[(seeds[0], candidate, nfe)]
        raw_delta = np.stack([
            np.mean([results[(seed, candidate, nfe)][key]
                     - results[(seed, comparator, nfe)][key] for seed in seeds], axis=0)
            for key in primary
        ], axis=1)
        by_sentence = np.stack([raw_delta[idx].mean(axis=0) for idx in repeats.values()])
        outcomes[comparator] = {
            "metrics": list(primary),
            f"{candidate}_minus_control": interval(by_sentence, draws),
        }
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=2500)
    parser.add_argument("--val-clips", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--family", choices=FAMILIES, default="path")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    ids = sorted(np.random.default_rng(548).choice(
        len(val.inputs), min(args.val_clips, len(val.inputs)), replace=False,
    ))
    inputs, targets = [val.inputs[i] for i in ids], [val.targets[i] for i in ids]
    poses, lengths = prepared_poses(train)
    use_timing_loss = args.family == "loss"
    warps = None if use_timing_loss else torch.as_tensor(
        training_warps(train.inputs, poses, lengths), device=device,
    )
    poses = torch.as_tensor(poses, device=device)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    train_text, val_text = (text_tensors(x, encoder, device) for x in (train.inputs, inputs))
    duration = duration_prior(train_text, val_text, torch.as_tensor(lengths, device=device).float())
    del encoder
    print(f"ready: {len(poses)} train / {len(inputs)} validation clips", flush=True)
    details = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "split": "val",
        "dataset": "csl_smplx",
        "train_clips": len(poses),
        "val_clips": len(inputs),
        "seeds": args.seeds,
        "updates": args.updates,
        "batch_size": args.batch_size,
        "text": TEXT,
        "subject": "short pose-space pilot, train-only repeat clocks, no codec",
        "results": {},
    }
    if use_timing_loss:
        details["subject"] = "short pose-space pilot, local differential arm–finger timing loss"
    args.output.mkdir(parents=True, exist_ok=True)
    summary_file = args.output / "summary.json"
    if summary_file.exists():
        if not args.resume:
            parser.error("output already contains pilot results, use --resume or a new directory")
        existing = json.loads(summary_file.read_text())
        if any(existing.get(key) != value for key, value in details.items() if key != "results"):
            parser.error("resume requires the original experiment settings")
        details["results"] = existing["results"]
    names = [row["name"] for row in inputs]
    groups = [sentence_key(row) for row in inputs]
    results = {}
    arms = FAMILIES[args.family]
    for seed in args.seeds:
        generator = torch.Generator(device=device).manual_seed(99923 + seed)
        noise = torch.randn((len(inputs), FRAMES, poses.shape[-1]),
                            device=device, generator=generator)
        for mode in arms:
            model = None
            for nfe in (5, 20):
                key = f"seed{seed}_{mode}_{nfe}nfe"
                archive = args.output / f"{key}.npz"
                if key in details["results"]:
                    with np.load(archive) as saved:
                        if saved["names"].tolist() != names or not np.array_equal(
                            saved["lengths"], duration,
                        ):
                            raise ValueError(f"saved evaluation manifest differs for {key}")
                        results[seed, mode, nfe] = {
                            k: saved[k] for k in saved.files if k not in ("names", "lengths")
                        }
                    print(f"resumed {key}", flush=True)
                    continue
                if model is None:
                    model = fit_model(poses, train_text, warps, mode, seed, args.updates,
                                      args.batch_size)
                pred = generate(model, val_text, duration, noise, nfe)
                scores, ratios = evaluate(pred, targets, include_timing=use_timing_loss)
                results[seed, mode, nfe] = scores
                row = {k: float(v.mean()) for k, v in scores.items()} | ratios
                details["results"][key] = row
                np.savez_compressed(archive, names=names, lengths=duration, **scores)
                print(f"seed={seed} {mode} {nfe} NFE: {row}", flush=True)
                summary_file.write_text(json.dumps(details, indent=2) + "\n")
    details["paired_validation"] = {
        str(nfe): summary(results, groups, args.seeds, nfe, arms) for nfe in (5, 20)
    }
    summary_file.write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    main()
