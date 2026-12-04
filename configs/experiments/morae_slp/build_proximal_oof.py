"""Generate train-only proximal states outside the supervised caption fold."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from configs.experiments.morae_slp.pilot_articulator_clock import generate_grid, train
from configs.experiments.morae_slp.pilot_hand_completion import PROXIMAL, PROXIMAL_ALIGNMENT
from configs.experiments.morae_slp.pilot_retimed_flow import (
    TEXT,
    TOKENS,
    duration_prior,
    prepared_poses,
    text_tensors,
)
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, sample
from methods.morae_slp.text import TextEncoder
from slp.data.sign_smplx import load_sign_smplx_split

def input_folds(rows: list[dict]) -> np.ndarray:
    """Keep alternate renders linked by either the text or the gloss in one fold."""
    governors = list(range(len(rows)))
    first = {}

    def find(i):
        while governors[i] != i:
            governors[i] = governors[governors[i]]
            i = governors[i]
        return i

    for i, row in enumerate(rows):
        for field in ("text", "gloss"):
            val = " ".join(row[field].casefold().split())
            key = (field, val)
            if val:
                j = first.setdefault(key, i)
                governors[find(i)] = find(j)
    assignments = {}
    totals = [0, 0]
    roots = np.array([find(i) for i in range(len(rows))])
    ids, counts = np.unique(roots, return_counts=True)
    for k, n in sorted(zip(ids, counts, strict=True), key=lambda kv: (-kv[1], kv[0])):
        fold = int(totals[1] < totals[0])
        assignments[k] = fold
        totals[fold] += n
    return np.array([assignments[k] for k in roots], dtype=np.int8)


def aligned(generated: np.ndarray, reference: np.ndarray,
            channels: list[int] = PROXIMAL) -> np.ndarray:
    a = np.ascontiguousarray(reference[..., PROXIMAL_ALIGNMENT], dtype=np.float64)
    b = np.ascontiguousarray(generated[..., PROXIMAL_ALIGNMENT], dtype=np.float64)
    return sample(generated[:, channels], fit_clock(a, b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("csl", "phoenix"), default="csl")
    parser.add_argument("--dev-output", type=Path)
    parser.add_argument("--dev-only", action="store_true",
                        help="Fit the first generator fold and export its matched-budget dev poses")
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--full", action="store_true",
                        help="Keep all generated channels on their native grid for hand repair")
    args = parser.parse_args()
    if args.steps < 1 or args.updates < 1:
        parser.error("steps and updates must both be positive")
    if args.dev_only and not args.dev_output:
        parser.error("--dev-only requires --dev-output")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path(f"configs/data/{args.dataset}_smplx.yaml").read_text())
    data = load_sign_smplx_split(cfg, "train")
    values, lengths = prepared_poses(data)
    dev = load_sign_smplx_split(cfg, "val") if args.dev_output else None
    folds = input_folds(data.inputs)
    if len(np.unique(folds)) != 2:
        raise ValueError("Unable to partition the caption/gloss groups into two folds")
    poses = torch.as_tensor(values, dtype=torch.float32, device=device)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    language = int(args.dataset == "csl")
    tokens, mask, text_ids = text_tensors(data.inputs, encoder, device, language)
    if dev:
        dev_text = text_tensors(dev.inputs, encoder, device, language)
    del encoder
    channels = list(range(poses.size(-1))) if args.full else PROXIMAL
    samples = np.empty((len(poses), FRAMES, len(channels)), dtype=np.float32)
    for fold in (0, 1):
        testing = torch.as_tensor(np.flatnonzero(folds == fold), device=device)
        fitting = torch.as_tensor(np.flatnonzero(folds != fold), device=device)
        model = train(poses[fitting], (tokens, mask, text_ids[fitting]), "sync", fold, args.updates)
        if fold == 0 and dev:
            dev_rng = torch.Generator(device=device).manual_seed(41324)
            eps = torch.randn((len(dev.inputs), FRAMES, 133), device=device, generator=dev_rng)
            fit_text = (tokens, mask, text_ids[fitting])
            dev_lengths = duration_prior(fit_text, dev_text, torch.as_tensor(
                lengths[fitting.cpu().numpy()], device=device, dtype=torch.float32))
            preds = torch.cat([
                generate_grid(model, dev_text, eps[ids], ids, 0., args.steps)
                for ids in torch.arange(len(dev.inputs), device=device).split(64)
            ]).cpu().numpy()
            args.dev_output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.dev_output, **{
                row["name"]: sample(q, np.linspace(0, FRAMES - 1, n)).astype(np.float32)
                for row, q, n in zip(dev.inputs, preds, dev_lengths, strict=True)
            })
            print(f"wrote matched coarse dev outputs to {args.dev_output}", flush=True)
        if args.dev_only:
            return
        rng = torch.Generator(device=device).manual_seed(41315 + fold)
        for batch in testing.split(64):
            eps = torch.randn((len(batch), FRAMES, 133), device=device, generator=rng)
            results = generate_grid(model, (tokens, mask, text_ids), eps, batch, 0., args.steps)
            for i, motion in zip(batch.tolist(), results.cpu().numpy(), strict=True):
                samples[i] = motion if args.full else aligned(motion, values[i])
        del model
        print(f"held-out fold {fold} generated {len(testing)} samples", flush=True)
    out = args.output
    names = [r["name"] for r in data.inputs]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, poses=samples, names=names, folds=folds, channels=channels,
             nfe=args.steps, alignment="native" if args.full else "onto_reference")
    summary = {
        "split": f"official {args.dataset} train only",
        "folds": np.bincount(folds).tolist(),
        "model_updates_per_fold": args.updates,
        "training_names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "state_channels": channels, "nfe": args.steps,
        "alignment": "native" if args.full else "onto_reference",
        "mse_to_true": float(np.mean((values[..., channels] - samples)**2)),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
