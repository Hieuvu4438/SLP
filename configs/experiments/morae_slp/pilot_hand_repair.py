"""Compare hand repair and joint generation within a five-call budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from configs.experiments.morae_slp.pilot_articulator_clock import (
    generate_grid,
    matched_captions,
    paired_intervals,
    rollout_contrast,
    train,
)
from configs.experiments.morae_slp.pilot_hand_completion import (
    HAND,
    PROXIMAL_ALIGNMENT,
    transplant,
)
from configs.experiments.morae_slp.pilot_retimed_flow import (
    TEXT,
    TOKENS,
    duration_prior,
    evaluate,
    prepared_poses,
    text_tensors,
)
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, sample
from methods.morae_slp.dit import LatentDiT
from methods.morae_slp.text import TextEncoder
from slp.data.sign_smplx import load_sign_smplx_split

REPAIR_MODES = ("direct", "gaussian", "residual")
HAND_DIM = HAND.stop - HAND.start
REPAIR_SIGMA = 0.15


class HandField(nn.Module):
    """A local hand endpoint with frozen coarse pose and token conditioning."""

    def __init__(self):
        super().__init__()
        self.dit = LatentDiT(133 + HAND_DIM, 1024, width=192, depth=4, heads=6,
                             max_frames=FRAMES, ff=768, dropout=0.0)

    def condition(self, text: tuple, ids: Tensor) -> dict:
        tokens, mask, mapping = text
        idx = mapping[ids]
        return self.dit.condition(tokens[idx].float(), mask[idx], torch.ones_like(ids),
                                  torch.zeros_like(ids, dtype=torch.bool))

    def forward(self, coarse: Tensor, anchor: Tensor, hand: Tensor,
                flow_time: Tensor, condition: dict) -> Tensor:
        frame = coarse.clone()
        frame[..., HAND] = hand
        x = torch.cat((frame, anchor), dim=-1)
        valid = torch.ones_like(x[..., 0], dtype=torch.bool)
        return self.dit(x, flow_time, valid, condition)[..., :HAND_DIM].float() + anchor


def aligned_train_targets(cache: Path, ref: np.ndarray, train_names: list[str]) -> tuple:
    with np.load(cache, allow_pickle=False) as data:
        generated = data["poses"]
        if (list(data["names"]) != train_names or generated.shape != ref.shape
                or data["alignment"].item() != "native" or int(data["nfe"]) != 3
                or data["channels"].tolist() != list(range(ref.shape[-1]))):
            raise ValueError("The cache must hold three-call native-grid outputs for the train IDs")
    if not np.isfinite(generated).all():
        raise ValueError("Nonfinite generated pose in cross-fitted cache")
    target = np.empty_like(generated[..., HAND])
    for i, (pose, raw) in enumerate(zip(generated, ref, strict=True)):
        a, b = [np.ascontiguousarray(x[:, PROXIMAL_ALIGNMENT], dtype=np.float64)
                for x in (pose, raw)]
        target[i] = sample(raw[:, HAND], fit_clock(a, b))
    return generated, target


def train_repair(poses: Tensor, target: Tensor, text: tuple, mode: str,
                 updates: int, seed: int) -> HandField:
    device = poses.device
    torch.manual_seed(seed)
    model = HandField().to(device)
    rng = torch.Generator(device=device).manual_seed(874 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
    for step in range(updates):
        ids = torch.randint(len(poses), (48,), generator=rng, device=device)
        coarse, goal = poses[ids], target[ids]
        anchor = coarse[..., HAND]
        eps = torch.randn(goal.shape, device=device, generator=rng)
        t = torch.rand((len(ids),), device=device, generator=rng)
        # Place mass on both evaluation times while retaining a continuous path.
        t = torch.where(t < .25, 0., torch.where(t < .5, .5, 2 * t - 1))
        if mode == "direct":
            t = torch.zeros_like(t)
            state = anchor
        else:
            if mode == "gaussian":
                anchor = torch.zeros_like(anchor)
            source = eps if mode == "gaussian" else anchor + REPAIR_SIGMA * eps
            state = torch.lerp(source, goal, t[:, None, None])
        with torch.autocast("cuda", torch.bfloat16):
            prediction = model(coarse, anchor, state, t, model.condition(text, ids))
        error = (prediction - goal).square()
        loss = .25 * error[..., :6].mean() + .75 * error[..., 6:].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 800 == 0 or step + 1 == updates:
            print(f"hand {mode} step {step + 1}/{updates}: {loss.item():.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def repair(model, coarse, text, captions, eps, mode):
    result = []
    for ids in torch.arange(len(coarse), device=coarse.device).split(48):
        pose = coarse[ids]
        anchor = pose[..., HAND] if mode != "gaussian" else torch.zeros_like(pose[..., HAND])
        if mode == "direct":
            state, nfe = anchor, 1
        elif mode == "gaussian":
            state, nfe = eps[ids], 2
        else:
            state, nfe = anchor + REPAIR_SIGMA * eps[ids], 2
        with torch.autocast("cuda", torch.bfloat16):
            cond = model.condition(text, captions[ids])
        for i in range(nfe):
            t = pose.new_full((len(ids),), i / nfe)
            with torch.autocast("cuda", torch.bfloat16):
                endpoint = model(pose, anchor, state, t, cond)
            state = torch.lerp(state, endpoint, 1. / (nfe - i))
        result.append(state.cpu().numpy())
    return np.concatenate(result)


def pose_lists(grid: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    return [sample(x, np.linspace(0, FRAMES - 1, n)).astype(np.float32)
            for x, n in zip(grid, lengths, strict=True)]


def keeping_correct(estimate, first, truth, rows) -> dict:
    differences = []
    for made, old, target in zip(estimate, first, truth, strict=True):
        r = sample(target, np.linspace(0, len(target) - 1, FRAMES))
        axes = [np.ascontiguousarray(x[:, PROXIMAL_ALIGNMENT], dtype=np.float64)
                for x in (old, r)]
        hand = sample(r[:, HAND], fit_clock(*axes))
        error = (old[:, HAND] - hand).reshape(FRAMES, -1, 3)
        new_error = (made - hand).reshape(error.shape)
        before, after = [(x**2).mean(axis=-1).ravel() for x in (error, new_error)]
        order = np.argsort(before)
        q = len(order) // 4
        differences.append([(after - before)[order[:q]].mean(),
                            (after - before)[order[-q:]].mean()])
    return {"columns": ["delta_on_lowest_error_quartile", "delta_on_highest_error_quartile"],
            "interval": paired_intervals(np.array(differences), rows)}


def save(output: Path, tag: str, names: list[str], prediction: list, numbers: dict):
    folder = output / tag
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "generation.npz", **dict(zip(names, prediction, strict=True)))
    np.savez_compressed(folder / "scores.npz", names=names, **numbers)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--v3-archive", type=Path,
                     help="Full validation predictions for the archived selected V3 recipe")
    cli.add_argument("--prepare", action="store_true",
                     help="Generate all three coarse validation budgets and stop")
    cli.add_argument("--base-updates", type=int, default=3600)
    cli.add_argument("--repair-updates", type=int, default=3400)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--clips", type=int, default=96)
    cli.add_argument("--modes", choices=REPAIR_MODES, nargs="+", default=list(REPAIR_MODES))
    args = cli.parse_args()
    if not args.prepare and args.cache is None:
        cli.error("Repair requires the cross-fitted --cache")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    fit = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    selection = sorted(np.random.default_rng(865).choice(len(val.inputs), args.clips, replace=False))
    rows, refs = [val.inputs[i] for i in selection], [val.targets[i] for i in selection]
    names = [r["name"] for r in rows]
    fit_names = [r["name"] for r in fit.inputs]
    ref_pose, ref_lengths = prepared_poses(fit)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    fit_text, val_text = (text_tensors(x, encoder, device) for x in (fit.inputs, rows))
    del encoder
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cap = torch.arange(len(rows), device=device)
    cache = out / "coarse.npz"
    if args.prepare:
        train_pose = torch.as_tensor(ref_pose, device=device)
        model = train(train_pose, fit_text, "sync", args.seed, args.base_updates)
        generator = torch.Generator(device=device).manual_seed(159 + args.seed)
        noise = torch.randn((len(rows), FRAMES, 133), device=device, generator=generator)
        lengths = duration_prior(fit_text, val_text, torch.as_tensor(ref_lengths,
                                 device=device, dtype=torch.float32))
        coarse = {str(n): torch.cat([generate_grid(model, val_text, noise[ids], ids, 0., n)
                                    for ids in cap.split(48)]).cpu().numpy() for n in (3, 4, 5)}
        np.savez(cache, names=names, lengths=lengths, seed=args.seed, **coarse)
        print(f"saved {cache}", flush=True)
        return
    with np.load(cache, allow_pickle=False) as packed:
        if packed["names"].tolist() != names or packed["seed"].item() != args.seed:
            raise ValueError("Coarse validation cache does not match the requested cohort or seed")
        lengths = packed["lengths"]
        coarse = {n: packed[str(n)] for n in (3, 4, 5)}
    result = {"split": "val", "clips": len(names), "seed": args.seed, "budget": 5,
              "training_steps": args.repair_updates, "repair_sigma": REPAIR_SIGMA,
              "crossfit_cache": str(args.cache), "runs": {}}
    baseline = {}
    decoded = {}
    for n in (3, 4, 5):
        decoded[n] = pose_lists(coarse[n], lengths)
        score, dynamic = evaluate(decoded[n], refs)
        tag = f"joint_{n}"
        baseline[n] = score
        result["runs"][tag] = {"base_nfe": n, "repair_nfe": 0,
                               "metrics": {k: float(x.mean()) for k, x in score.items()} | dynamic}
        save(out, tag, names, decoded[n], score)
        print(tag, result["runs"][tag]["metrics"], flush=True)
    if args.v3_archive:
        with np.load(args.v3_archive, allow_pickle=False) as packed:
            if set(packed.files) != {r["name"] for r in val.inputs}:
                raise ValueError("V3 archive does not cover the same official validation manifest")
            v3 = [packed[name] for name in names]
        score, dynamic = evaluate(v3, refs)
        result["runs"]["v3"] = {
            "archive": str(args.v3_archive), "base_nfe": 5, "repair_nfe": 0,
            "metrics": {k: float(x.mean()) for k, x in score.items()} | dynamic,
        }
        save(out, "v3", names, v3, score)
        print("v3", result["runs"]["v3"]["metrics"], flush=True)
    train_generated, train_targets = aligned_train_targets(args.cache, ref_pose, fit_names)
    del ref_pose
    train_generated = torch.as_tensor(train_generated, device=device)
    train_targets = torch.as_tensor(train_targets, device=device)
    donor = torch.as_tensor(matched_captions(rows, np.array([len(x) for x in refs])), device=device)
    eps = torch.randn((len(rows), FRAMES, HAND_DIM), device=device,
                      generator=torch.Generator(device=device).manual_seed(6111 + args.seed))
    for mode in args.modes:
        field = train_repair(train_generated, train_targets, fit_text, mode,
                             args.repair_updates, args.seed)
        for n in ((3, 4) if mode == "direct" else (3,)):
            source = torch.as_tensor(coarse[n], device=device)
            detail = repair(field, source, val_text, cap, eps, mode)
            wrong = repair(field, source, val_text, donor, eps, mode)
            prediction = transplant(decoded[n], detail)
            alternative = transplant(decoded[n], wrong)
            score, dynamic = evaluate(prediction, refs)
            tag = f"{mode}_from_{n}"
            result["runs"][tag] = {
                "base_nfe": n, "repair_nfe": 1 if mode == "direct" else 2,
                "metrics": {k: float(x.mean()) for k, x in score.items()} | dynamic,
                "columns": list(score),
                "delta_from_joint_5": paired_intervals(
                    np.stack([v - baseline[5][k] for k, v in score.items()], axis=1), rows),
                "perturb_caption": rollout_contrast(prediction, alternative, refs, rows,
                                                     PROXIMAL_ALIGNMENT),
                "keeping_correct": keeping_correct(detail, coarse[n], refs, rows),
            }
            save(out, tag, names, prediction, score)
            (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
            print(tag, result["runs"][tag]["metrics"], flush=True)


if __name__ == "__main__":
    main()
