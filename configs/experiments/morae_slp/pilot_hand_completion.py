"""Complete wrist rotations and fingers while holding the proximal motion fixed."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_articulator_clock import (
    EndpointField,
    matched_captions,
    paired_intervals,
    rollout_contrast,
)
from configs.experiments.morae_slp.pilot_retimed_flow import (
    TEXT,
    TOKENS,
    evaluate,
    prepared_poses,
    text_tensors,
)
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    fit_clock,
    sample,
    sentence_key,
    signer,
)
from methods.morae_slp.proximal_transport import replace_proximal, transport_proximal
from methods.morae_slp.text import TextEncoder
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats

HAND = slice(24, 120)
PROXIMAL_ALIGNMENT = slice(12, 24)
PROXIMAL = [*range(24), *range(120, 133)]


def sibling_proximal(poses: np.ndarray, inputs: list[dict], lengths: np.ndarray):
    """Align another signer of the same transcript and gloss to each clean target."""
    groups = defaultdict(list)
    for i, row in enumerate(inputs):
        groups[sentence_key(row)].append(i)
    result = poses.copy()
    exists = np.zeros(len(inputs), dtype=bool)
    arm = np.ascontiguousarray(poses[..., PROXIMAL_ALIGNMENT], dtype=np.float64)
    for i, row in enumerate(inputs):
        candidates = [j for j in groups[sentence_key(row)] if signer(inputs[j]) != signer(row)]
        if candidates:
            j = min(candidates, key=lambda k: (abs(np.log(lengths[k] / lengths[i])), k))
            result[i] = sample(poses[j], fit_clock(arm[i], arm[j]))
            exists[i] = True
    return result, exists


def read_oof(path: Path, raw: np.ndarray, inputs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if (archive["names"].tolist() != [r["name"] for r in inputs]
                or archive["channels"].tolist() != PROXIMAL
                or not np.array_equal(np.unique(archive["folds"]), [0, 1])
                or archive["poses"].shape != (len(raw), raw.shape[1], len(PROXIMAL))):
            raise ValueError("Cross-fitted proximal archive does not match the training manifest")
        pose = raw.copy()
        pose[..., PROXIMAL] = archive["poses"]
    if not np.isfinite(pose).all():
        raise ValueError("Cross-fitted proximal archive includes nonfinite poses")
    return pose, np.ones(len(raw), dtype=bool)


def train(poses, texts, updates: int, seed: int, mode: str, observed_proximal=None):
    torch.manual_seed(seed)
    model = EndpointField().cuda()
    rng = torch.Generator(device="cuda").manual_seed(478 + seed)
    perturb_rng = torch.Generator(device="cuda").manual_seed(11478 + seed)
    mean, std = [torch.as_tensor(x, device="cuda") for x in soke_stats()]
    scale = poses.new_tensor([.08, .08, .22, .22, .22, .22]).view(1, 1, 6, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
    for step in range(updates):
        ids = torch.randint(len(poses), (48,), device="cuda", generator=rng)
        data = poses[ids]
        if observed_proximal is not None:
            donor, available = observed_proximal
            use = (torch.rand(len(ids), generator=perturb_rng, device="cuda") < .75)
            use &= available[ids]
            proximal = torch.where(use[:, None, None], donor[ids], data)
            changed = replace_proximal(data, proximal, mean, std, mode.endswith("global"))
            data = torch.where(use[:, None, None], changed, data)
        elif mode != "none":
            control = torch.randn((len(ids), 18, 5), generator=perturb_rng, device="cuda")
            controls = F.interpolate(control, size=poses.shape[1], mode="linear",
                                     align_corners=True).transpose(1, 2)
            use = torch.rand(len(ids), generator=perturb_rng, device="cuda") < .75
            delta = controls.unflatten(-1, (6, 3)).clamp(-2, 2) * scale
            data = transport_proximal(data, delta * use[:, None, None, None],
                                      mean, std, preserve_global=mode == "global")
        hand = data[:, :, HAND]
        time = torch.rand(len(ids), device="cuda", generator=rng)
        progress = torch.stack((torch.ones_like(time), time), dim=1)
        eps = torch.randn(hand.shape, device="cuda", generator=rng)
        observed = data.clone()
        observed[:, :, HAND] = torch.lerp(eps, hand, time[:, None, None])
        drop = torch.rand(len(ids), device="cuda", generator=rng) < .18
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(observed, progress, model.condition(texts, ids, drop))
        loss = (pred[:, :, HAND] - hand).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0 or step + 1 == updates:
            print(f"{mode} hand completion update {step + 1}/{updates}: {loss.item():.4f}",
                  flush=True)
    return model.eval()


@torch.no_grad()
def completion(model, given, texts, ids, confidence, eps, nfe: int):
    results = []
    for work in torch.arange(len(given), device="cuda").split(48):
        state = given[work].clone()
        state[:, :, HAND] = eps[work]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = model.condition(texts, ids[work], ~confidence[work])
        for i in range(nfe):
            t = torch.full((len(work),), i / nfe, device="cuda")
            progress = torch.stack((torch.ones_like(t), t), dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(state, progress, cond)
            state[:, :, HAND].lerp_(pred[:, :, HAND], 1. / (nfe - i))
        results.append(state[:, :, HAND].cpu().numpy())
    return np.concatenate(results)


def transplant(given: list[np.ndarray], hand: np.ndarray) -> list[np.ndarray]:
    results = []
    for pose, here in zip(given, hand, strict=True):
        target = pose.copy()
        target[:, HAND] = sample(here, np.linspace(0, FRAMES - 1, len(target)))
        results.append(target)
    return results


def phase_grid(items: list[np.ndarray]) -> np.ndarray:
    return np.stack([sample(q, np.linspace(0, len(q) - 1, FRAMES)) for q in items])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=4200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--proximal-noise", default="none",
                        choices=("none", "local", "global", "sibling_local", "sibling_global",
                                 "oof_local", "oof_global"))
    parser.add_argument("--oof-proximal", type=Path)
    parser.add_argument("--matched-oracle-length", action="store_true")
    args = parser.parse_args()
    if args.proximal_noise.startswith("oof") != (args.oof_proximal is not None):
        parser.error("Cross-fitted noise modes require --oof-proximal")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    val = load_sign_smplx_split(cfg, "val")
    train_set = load_sign_smplx_split(cfg, "train")
    labels = {row["name"]: i for i, row in enumerate(val.inputs)}
    with np.load(args.generation, allow_pickle=False) as f:
        names, baseline = f.files, [f[x] for x in f.files]
    indexes = [labels[x] for x in names]
    target = [val.targets[i] for i in indexes]
    inputs = [val.inputs[i] for i in indexes]
    raw, lengths = prepared_poses(train_set)
    observed_proximal = None
    donor_count = 0
    if args.oof_proximal or args.proximal_noise.startswith("sibling"):
        if args.oof_proximal:
            donor, available = read_oof(args.oof_proximal, raw, train_set.inputs)
        else:
            donor, available = sibling_proximal(raw, train_set.inputs, lengths)
        donor_count = int(available.sum())
        observed_proximal = (torch.as_tensor(donor, device=device),
                             torch.as_tensor(available, device=device))
    train_pose = torch.as_tensor(raw, device=device)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    fit_text, val_text = (text_tensors(x, encoder, device) for x in (train_set.inputs, inputs))
    del encoder
    model = train(train_pose, fit_text, args.updates, args.seed, args.proximal_noise,
                  observed_proximal)
    generator = torch.Generator(device=device).manual_seed(12778)
    eps = torch.randn((len(inputs), FRAMES, 96), generator=generator, device=device)
    ids = torch.arange(len(inputs), device=device)
    true = torch.ones(len(inputs), dtype=torch.bool, device=device)
    swapped = torch.tensor(matched_captions(inputs, np.array([len(x) for x in target])),
                           device=device)
    original, speeds = evaluate(baseline, target)
    outputs = {"seed": args.seed, "updates": args.updates, "split": "val",
               "source": str(args.generation), "n": len(inputs),
               "proximal_noise": args.proximal_noise,
               "eligible_training_donors": donor_count,
               "baseline": {k: float(v.mean()) for k, v in original.items()} | speeds,
               "completions": {}, "metric_order": list(original)}
    args.output.mkdir(parents=True, exist_ok=True)
    scopes = [("generated_proximal", baseline), ("true_proximal", target)]
    if args.matched_oracle_length:
        scopes.append(("true_proximal_matched_length", [
            sample(pose, np.linspace(0, len(pose) - 1, len(pred))).astype(np.float32)
            for pose, pred in zip(target, baseline, strict=True)
        ]))
    for scope, fixed in scopes:
        groomed = torch.as_tensor(phase_grid(fixed), dtype=torch.float32, device=device)
        variants = [completion(model, groomed, val_text, pair_ids, keep, eps, 5)
                    for pair_ids, keep in ((ids, true), (swapped, true), (ids, ~true))]
        own, wrong, null = [transplant(fixed, h) for h in variants]
        score, dynamic = evaluate(own, target)
        out = {"metrics": {k: float(v.mean()) for k, v in score.items()} | dynamic,
               "caption_swap": rollout_contrast(own, wrong, target, inputs, PROXIMAL_ALIGNMENT),
               "caption_drop": rollout_contrast(own, null, target, inputs, PROXIMAL_ALIGNMENT),
               "delta_from_baseline": paired_intervals(
                   np.stack([score[k] - original[k] for k in original], axis=1), inputs)}
        outputs["completions"][scope] = out
        np.savez_compressed(args.output / f"{scope}.npz", **dict(zip(names, own, strict=True)))
        np.savez_compressed(args.output / f"{scope}_scores.npz", names=names, **score)
        (args.output / "summary.json").write_text(json.dumps(outputs, indent=2) + "\n")
        print(f"{scope}: {out['metrics']}", flush=True)


if __name__ == "__main__":
    main()
