"""Test time-localized lexical residual supervision at the first V3 field evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.pilot_v3_cue_bridge import CueAdapter, data_in_chunks, roll
from configs.experiments.morae_slp.pilot_v3_latent_readout import select
from configs.experiments.morae_slp.probe_lexical_alignment import LocalGloss, VIEW, token_support
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, interval, sample
from configs.experiments.morae_slp.probe_v3_caption_time import lexical_pairs, token_data
from methods.morae_slp.data import valid_frames
from methods.morae_slp.flow import to_target
from methods.morae_slp.gloss import GlossVocab
from methods.morae_slp.method import Method
from methods.morae_slp.text import masked_pool
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.tracking.run import RunContext


def grids(poses):
    axes = [sample(p, np.linspace(0, len(p) - 1, FRAMES)) for p in poses]
    return np.stack(axes, dtype=np.float32)


def phase_grid(poses, lengths):
    coords = (lengths[:, None] - 1) * torch.linspace(0., 1., FRAMES, device=poses.device)
    start = coords.long()
    stop = (start + 1).minimum(lengths[:, None] - 1)
    channels = poses.shape[-1]
    left = poses.gather(1, start[..., None].expand(-1, -1, channels))
    right = poses.gather(1, stop[..., None].expand(-1, -1, channels))
    return left.lerp(right, (coords - start)[..., None])


@torch.no_grad()
def initial_cache(model, rows, data, lens):
    feats, masks, langs, _ = data
    x, z = [], []
    for start in range(0, len(rows), 16):
        stop = min(len(rows), start + 16)
        ix = slice(start, stop)
        lengths = lens[ix].tolist()
        keep = valid_frames(torch.as_tensor(lengths, device=model.device), max(lengths))
        # Consecutive items describe the two captions of a pair, at identical noise and length.
        state = model._noise([f"pair-fit/{k // 2}" for k in range(start, stop)], lengths)
        state = state * model.sampler["temperature"]
        time = state.new_zeros(len(state))
        with precision_context(model.device, model.precision):
            cond = model.gen.dit.condition(feats[ix], masks[ix], langs[ix],
                                           torch.zeros_like(langs[ix], dtype=torch.bool))
            pred = model.gen.dit(state, time, keep, cond).float()
        target = to_target(pred, state, time, model.prediction)
        x.extend(v[:n].cpu().clone() for v, n in zip(state, lengths, strict=True))
        z.extend(v[:n].cpu().clone() for v, n in zip(target, lengths, strict=True))
    return x, z, masked_pool(feats.float(), masks).clone()


def lexical_residual(pose, weight):
    # Keep channel scales in V3's pose coordinates. Read a separate phase window in each clip.
    hand = (pose[..., 24:120] * weight[..., None]).sum(dim=-2)
    return hand[0::2] - hand[1::2]


def fit_adapter(model, cache, lens, targets, masks, arm, updates):
    torch.manual_seed(619)
    rng = np.random.default_rng(619)
    dev = model.device
    layer = CueAdapter(model.space.latent_dim).to(dev)
    opt = torch.optim.AdamW(layer.parameters(), lr=5e-4)
    if arm == "shifted":
        masks = torch.roll(masks, FRAMES // 3, dims=1)
    x_store, z_store, text = cache
    for step in range(updates):
        chosen = rng.choice(len(lens) // 2, 8, replace=False)
        ids = np.stack([2 * chosen, 2 * chosen + 1], axis=-1).reshape(-1)
        t = torch.as_tensor(lens[ids], device=dev)
        max_len = int(lens[ids].max())
        x, z = [
            torch.nn.utils.rnn.pad_sequence([s[i] for i in ids], batch_first=True).to(dev)
            for s in (x_store, z_store)
        ]
        keep = valid_frames(t, max_len)
        delta = layer(x, z, text[ids], keep)
        decoded = model.space.decode_flow(z + delta, t)
        pose = phase_grid(decoded, t)
        ref = targets[ids]
        geom = F.mse_loss(pose[..., 24:120], ref[..., 24:120])
        geom = geom + .4 * F.mse_loss(pose[..., :24], ref[..., :24])
        loss = geom + .1 * delta.square().sum() / (keep.sum() * delta.shape[-1])
        if arm != "absolute":
            weights = masks[ids]
            loss = loss + .5 * F.mse_loss(lexical_residual(pose, weights),
                                          lexical_residual(ref, weights))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 200 == 0 or step + 1 == updates:
            print(arm, step + 1, round(float(loss.detach()), 5), flush=True)
    return layer.eval()


def saved_pairs(probes, split, device):
    masks = json.loads((probes / "body_train_masks.json").read_text())
    if masks["train_ids"] != [r["name"] for r in split.inputs]:
        raise ValueError("Cached alignments use a different train manifest")
    pairs = [tuple(map(int, key.split("|"))) for key in masks["pairs"]]
    order = [i for p in pairs for i in p]
    weights = [m[key] for m in masks["pairs"].values() for key in ("left_mass", "right_mass")]
    return [split.inputs[i] for i in order], grids([split.targets[i] for i in order]), torch.tensor(
        weights, dtype=torch.float32, device=device
    )


@torch.no_grad()
def reader(probes, part, fold, vocab, device):
    channels = np.arange(133)[VIEW[part]]
    net = LocalGloss(len(channels), len(vocab)).to(device).eval().requires_grad_(False)
    net.load_state_dict(torch.load(probes / f"{part}_fold{fold}.pt",
                                   map_location=device, weights_only=True))
    return net


@torch.no_grad()
def evaluate_lexical(model, probes, train, dev, data, adapter, seed):
    device = model.device
    vocab = GlossVocab.from_items(train.inputs)
    by_fold = input_folds(train.inputs)
    counts = [Counter(label for i in np.flatnonzero(by_fold != f)
                      for label in vocab.encode(train.inputs[i].get("gloss")).tolist())
              for f in (0, 1)]
    pairs, _ = lexical_pairs(dev.inputs)
    feat, tokens, lang, lens = data
    outputs = []
    for i, j in pairs:
        # Identical timestamps and source state in each pair, including the untouched V3 arm.
        common = round((int(lens[i]) + int(lens[j])) / 2)
        ids = [i, j]
        shared = dev.inputs[i] | {"name": f"lexical-val/{seed}/{dev.inputs[i]['name']}"}
        pair_data = feat[ids], tokens[ids], lang[ids], np.repeat(common, 2)
        pred, _ = roll(model, pair_data, [shared, shared], np.arange(2), adapter, 0)
        outputs.extend(pred)
    if not outputs:
        return {}
    target = grids([dev.targets[i] for pair in pairs for i in pair])
    gen = grids(outputs)
    rows = {}
    for fold in (0, 1):
        body = reader(probes, "body", fold, vocab, device)
        fingers = reader(probes, "fingers", fold, vocab, device)
        align = body(torch.as_tensor(target[:, :, VIEW["body"]], device=device)).cpu().numpy()
        emissions = fingers(torch.as_tensor(gen[:, :, VIEW["fingers"]],
                                            device=device)).cpu().numpy()
        stats = []
        for k, (i, j) in enumerate(pairs):
            a, b = [vocab.encode(dev.inputs[q].get("gloss")).tolist() for q in (i, j)]
            if 1 in a or 1 in b:
                continue
            swapped = next(p for p, (u, v) in enumerate(zip(a, b, strict=True)) if u != v)
            if min(counts[fold][a[swapped]], counts[fold][b[swapped]]) < 3:
                continue
            _, wa = token_support(align[2 * k], a, b, swapped)
            _, wb = token_support(align[2 * k + 1], b, a, swapped)
            margin = emissions[2 * k:2 * k + 2, :, a[swapped]]
            margin = margin - emissions[2 * k:2 * k + 2, :, b[swapped]]
            actual = wa @ target[2 * k, :, 24:120] - wb @ target[2 * k + 1, :, 24:120]
            estimate = wa @ gen[2 * k, :, 24:120] - wb @ gen[2 * k + 1, :, 24:120]
            stats.append([.5 * (wa @ margin[0] - wb @ margin[1]),
                          np.mean((estimate - actual) ** 2),
                          np.dot(actual, estimate) /
                          max(np.linalg.norm(actual) * np.linalg.norm(estimate), 1e-9)])
        rows[str(fold)] = stats
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--clips", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(args.run / "config.yaml")
    train, dev = [load_sign_smplx_split(cfg, split) for split in ("train", "val")]
    cfg["method"]["sampler"].update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                                    temperature=args.temperature, decoder="mean")
    cfg["method"]["export_predictions"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    model = Method(cfg, RunContext(args.output, args.seed, logging.getLogger(__name__)))
    model.load_checkpoint(args.run / "checkpoints/model.pt")
    model.gen.eval().requires_grad_(False)
    fit, targets, masks = saved_pairs(args.probes, train, model.device)
    targets = torch.as_tensor(targets, device=model.device)
    data = data_in_chunks(model, fit)
    lengths = np.repeat(np.rint(data[-1].reshape(-1, 2).mean(axis=1)).astype(int), 2)
    cache = initial_cache(model, fit, data, lengths)
    del data
    print("cached", len(fit) // 2, "paired initial states", flush=True)
    rows, references = select(dev, args.clips, 303)
    val_data = token_data(model, rows)
    lex_data = data_in_chunks(model, dev.inputs)
    result = {
        "split": "val", "fit_pairs": len(fit) // 2, "n": len(rows), "nfe": 5,
        "seed": args.seed, "updates": args.updates, "columns_lexical": [
            "finger_CTC_margin", "hand_pose_contrast_mse", "hand_pose_contrast_cosine"
        ], "arms": {},
    }
    baseline, baseline_lex = None, None
    for arm in ("base", "absolute", "shifted", "localized"):
        adapter = None if arm == "base" else fit_adapter(
            model, cache, lengths, targets, masks, arm, args.updates
        )
        pred = []
        for start in range(0, len(rows), 12):
            ids = np.arange(start, min(len(rows), start + 12))
            poses, _ = roll(model, val_data, rows, ids, adapter, 0)
            pred.extend(poses)
        scores, dynamics = evaluate(pred, references)
        lex = evaluate_lexical(model, args.probes, train, dev, lex_data, adapter, args.seed)
        stats = {"metrics": {k: float(x.mean()) for k, x in scores.items()} | dynamics,
                 "lexical_rows_by_fold": lex}
        if arm == "base":
            baseline, baseline_lex = scores, lex
        else:
            stats["delta_from_baseline"] = paired_intervals(
                np.stack([v - baseline[k] for k, v in scores.items()], axis=1), rows
            )
            stats["columns"] = list(scores)
        if lex:
            stats["lexical_by_fold"] = {}
            for k, values in lex.items():
                if not values:
                    continue
                draw = np.random.default_rng(619).integers(len(values), size=(5000, len(values)))
                stats["lexical_by_fold"][k] = {
                    "count": len(values), "metrics": interval(np.asarray(values), draw),
                    "delta_from_base": interval(np.asarray(values) - baseline_lex[k], draw),
                }
        result["arms"][arm] = stats
        location = args.output / arm
        location.mkdir(exist_ok=True)
        np.savez_compressed(location / "generation.npz",
                            **{r["name"]: p for r, p in zip(rows, pred, strict=True)})
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(arm, stats["metrics"], flush=True)


if __name__ == "__main__":
    main()
