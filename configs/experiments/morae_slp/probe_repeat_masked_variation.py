"""Separate lexical information in real targets from learned sample variation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_repeat_masked_signs import (
    RANK,
    SAMPLES,
    DistributionPredictor,
    hardness,
    interval,
    linked,
    predict,
    rms,
    score_energy,
    split_rows,
    target_coordinates,
    views,
)


def pair_distance(x):
    a, b = torch.triu_indices(x.shape[1], x.shape[1], 1, device=x.device)
    return rms(x[:, a] - x[:, b]).mean(1)


def lexical_values(x, source, other, decoys):
    valid = rms(x[source] - x[other])
    wrong = rms(x[source] - x[decoys])
    margin = wrong - valid
    return torch.stack(((margin > 0).float(), margin, valid, wrong), dim=1).cpu().numpy()


def lexical_metrics(features, probe, decoys, names):
    selected = {}
    raw = {}
    for scope, pairs in decoys.items():
        if not pairs:
            continue
        ix, negative = torch.tensor(pairs, device=probe.device).T
        a, b = probe[ix].T
        caps = np.asarray(names)[ix.tolist()]
        raw[f"lexical_{scope}_caption"] = caps
        selected[scope] = {}
        for label, x in features.items():
            y = lexical_values(x, a, b, negative)
            raw[f"lexical_{scope}_{label}"] = y
            selected[scope][label] = interval(y, caps)
    return selected, raw


def score_variation(samples, reference):
    return torch.stack((score_energy(samples, reference), pair_distance(samples)), 1).cpu().numpy()


def different_caption_permutation(names, order):
    """Rotate contiguous caption groups so every donor has a different caption."""
    sizes = Counter(names)
    offset = max(sizes.values())
    if 2 * offset > len(names):
        raise ValueError("A caption contains more than half the queries")
    sorted_order = sorted(order, key=names.__getitem__)
    permuted = sorted_order[offset:] + sorted_order[:offset]
    output = [0] * len(names)
    for target, donor in zip(sorted_order, permuted, strict=True):
        output[target] = donor
    return output


@torch.inference_mode()
def run(args):
    torch.manual_seed(341)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.cache, weights_only=True, map_location="cpu", mmap=True)
    rows = data["rows"]
    fit, dev, signers = split_rows(rows, args.fold)
    dev_pairs = views(linked(rows, dev), disjoint=True)
    fit_pairs = views(linked(rows, fit), disjoint=True)
    train = torch.tensor(fit, device=device)
    probe = torch.tensor(dev_pairs, device=device)
    repeats = torch.tensor(fit_pairs, device=device)
    names = [rows[a]["caption"] for a, _ in dev_pairs]
    decoys = {"exact": hardness(rows, dev_pairs, dev),
              "one_neighbor": hardness(rows, dev_pairs, dev, near=True)}
    duration = torch.tensor([np.log(r["duration"]) for r in rows], device=device, dtype=torch.float32)
    physical = torch.cat((data["geometry"].to(device).flatten(1), duration[:, None]), dim=1)
    coord, restore, standardized = target_coordinates(physical, train, RANK)
    torch.manual_seed(341)
    jepa, jepa_restore, jepa_full = target_coordinates(data["teacher"].to(device), train, RANK)
    geometry = standardized[:, :-1].reshape(len(rows), 12, 48)
    lexical, values = lexical_metrics({
        "duration": standardized[:, -1:], "finger_shape": geometry[..., :30].flatten(1),
        "wrist_orientation": geometry[..., 30:42].flatten(1), "wrist_path": geometry[..., 42:].flatten(1),
        "physical_without_duration": standardized[:, :-1], "physical_full": standardized,
        "physical_rank64": coord @ restore, "jepa_full": jepa_full, "jepa_rank64": jepa @ jepa_restore,
    }, probe, decoys, names)
    del jepa_full

    bank = {k: data[k].to(device) for k in ("context", "clips", "text", "valid")}
    bank["ordinal"] = torch.tensor([r["ordinal"] for r in rows], device=device)
    rng = torch.Generator(device=device).manual_seed(8189)
    noise = torch.randn((len(probe), SAMPLES, 48), device=device, generator=rng)
    order = torch.randperm(len(probe), device=device, generator=rng).tolist()
    permutation = different_caption_permutation(names, order)
    far = torch.tensor(permutation, device=device)
    in_fit = coord[repeats] @ restore
    typical = rms(in_fit[:, 0] - in_fit[:, 1]).mean()
    residual_pool = (in_fit[:, 0] - in_fit[:, 1]) / (2 ** .5)
    draw = torch.randint(len(repeats), (len(probe), SAMPLES), device=device, generator=rng)
    sign = (2 * torch.randint(2, draw.shape, device=device, generator=rng) - 1)[..., None]
    common = residual_pool[draw] * sign
    common -= common.mean(1, keepdim=True)
    common = typical / pair_distance(common).mean() * common
    refs = standardized[probe]
    summary = {"fold": args.fold, "signers": signers, "dev_pairs": len(probe),
               "train_pairs": len(repeats), "train_rank64_repeat_distance": typical.item(),
               "lexical_columns": ["win_rate", "margin", "positive_distance", "negative_distance"],
               "lexical": lexical, "variation_columns": ["energy_score", "sample_distance"],
               "variation": {}}
    for label in ("geometry_single", "jepa_repeat"):
        model = DistributionPredictor(bank["text"].shape[-1]).to(device).eval()
        path = args.checkpoints / f"{label}.pt"
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        pred = predict(model, bank, probe[:, 0], restore, noise, "joint")
        center = pred.mean(1, keepdim=True)
        deviation = pred - center
        # The ratio uses train reference spread and predictions only, without dev targets.
        scale = typical / pair_distance(deviation).mean()
        controls = {"learned": pred, "point_mass": center.expand_as(pred),
                    "permuted_learned": center + deviation[far], "shared_train_repeat": center + common,
                    "rescaled_learned": center + scale * deviation,
                    "rescaled_permuted": center + scale * deviation[far]}
        scores = {k: score_variation(v, refs) for k, v in controls.items()}
        summary["variation"][label] = {
            "scaling_factor": scale.item(), "arms": {k: interval(v, names) for k, v in scores.items()},
            "paired_against_learned": {k: interval(scores["learned"] - v, names) for k, v in scores.items()
                                       if k != "learned"},
        }
        values.update({f"variation_{label}_{k}": v for k, v in scores.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.output / "scores_by_query.npz", caption=names, **values)
    print(args.fold, summary["dev_pairs"], summary["train_rank64_repeat_distance"],
          {label: {k: [round(x, 4) for x in v["mean"]] for k, v in value["arms"].items()}
           for label, value in summary["variation"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
