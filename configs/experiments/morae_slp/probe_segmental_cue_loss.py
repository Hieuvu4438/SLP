"""Test whether missing lexical evidence is explained by clock, bandwidth or articulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct, idct

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_segmental_grounding import (
    already_probed,
    decode,
    evidence,
    measure,
    partition,
    represent,
    sequence_rows,
)
from configs.experiments.morae_slp.prepare_receiver_oof import resample, retime
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import hand_chart, write_chart
from methods.morae_slp.retrieval import normalise
from methods.morae_slp.segmental_grounding import LocalGlossEvidence, duration_ratios, normalized_phases
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss


def match_bandwidth(real, generated):
    """Attenuate each real feature's frequencies to the generated ensemble power."""
    a = dct(real, axis=1, norm="ortho")
    b = dct(generated, axis=1, norm="ortho")
    ratio = np.sqrt((b ** 2).mean(0) / (a ** 2).mean(0).clip(min=1e-10)).clip(0., 1.)
    ratio[0] = 1.  # Retain stationary positions and shape.
    return idct(a * ratio[None], axis=1, norm="ortho")


def replace_hands(body, from_pose, stats):
    return torch.cat([
        write_chart(x, hand_chart(h, stats), stats)
        for x, h in zip(body.split(48), from_pose.split(48), strict=True)
    ])


def core_rank(scores, words, bounds):
    phase = normalized_phases(len(scores))
    hits, margins = [], []
    for i, word in enumerate(words):
        competing = (words != word) & (words > 1)
        if word <= 1 or not competing.any():
            continue
        a, b = bounds[i:i + 2]
        active = ((phase - a) >= .20 * (b - a)) & ((b - phase) >= .20 * (b - a))
        if not active.any():
            active[np.argmin(np.abs(phase - .5 * (a + b)))] = True
        means = scores[active].mean(0)
        margin = means[i] - means[competing].max()
        hits.append(float(margin > 0))
        margins.append(margin)
    return [np.mean(hits), np.mean(margins)] if hits else [np.nan, np.nan]


def velocity(poses, moments):
    return (np.diff(poses, axis=1) / moments[1].cpu().numpy()).std()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train")
    dev = load_sign_smplx_split(cfg, "val")
    raw_fit = torch.load(args.cache / "fit.pt", weights_only=True, mmap=True)
    val = torch.load(args.cache / "dev.pt", weights_only=True, mmap=True)
    vocab = torch.load(args.cache / "atlas.pt", weights_only=True, mmap=True)["vocab"]
    fit, _ = partition(raw_fit["names"], train.inputs, dev.inputs)
    ratio, counts = duration_ratios(raw_fit["words"][fit].numpy(), raw_fit["bounds"][fit].numpy(),
                                   max(vocab.values()) + 1)
    v3 = val["v3"]
    all_ids = v3["known_ids"].numpy()
    repeat = already_probed(args.repeat_cache)
    selection = [j for j, i in enumerate(all_ids) if normalise(dev.inputs[i]["text"]) not in repeat]
    ids = all_ids[selection]
    rows = [dev.inputs[i] for i in ids]
    words_pad = v3["known"]["words"][selection]
    true_words = sequence_rows(words_pad)
    bounds = [b[:len(q) + 1] for b, q in zip(v3["bounds"][selection].numpy(), true_words, strict=True)]
    real = np.stack([resample(dev.targets[i]) for i in ids])
    generated = v3["source"][ids].float().numpy()
    coarse = val["coarse"]["source"][ids].float().numpy()
    warped, dock = zip(*(retime(x, r, b) for x, r, b in zip(generated, real, bounds, strict=True)), strict=True)
    tensors = [torch.from_numpy(p).to(device) for p in (real, generated, coarse, np.stack(warped))]
    true, v3_pose, coarse_pose, retimed = tensors
    stats = tuple(torch.as_tensor(t, device=device) for t in standard_pose())
    rig = SigningEndpointLoss(None).to(device).eval()
    features = {key: represent(x, rig, device, True) for key, x in (
        ("real", true), ("v3", v3_pose), ("coarse", coarse_pose), ("retimed", retimed),
        ("v3_with_real_hands", replace_hands(v3_pose, true, stats)),
        ("real_with_v3_hands", replace_hands(true, v3_pose, stats)),
    )}
    slow = match_bandwidth(features["real"].float().cpu().numpy(), features["v3"].float().cpu().numpy())
    features["bandwidth_matched_real"] = torch.from_numpy(slow).to(device)
    state = torch.load(args.checkpoint, weights_only=True, map_location=device)
    model = LocalGlossEvidence(features["real"].shape[-1], len(counts)).to(device).eval()
    model.load_state_dict(state["model"])
    frame_count = real.shape[1]
    report = {"data": args.data, "scope": "dev captions outside repeated-sign probe", "clips": len(ids),
              "columns": ["core_top1", "core_margin", "occurrence_frames", "boundary_mae_pct"],
              "held_model": str(args.checkpoint), "arms": {}, "paired": {}}
    measured = {}
    for key, value in features.items():
        lex = evidence(model, value, state["offset"], words_pad, counts >= 4)
        partitions = decode(lex, true_words, ratio, state["calibration"]["weight"], None)
        for label, targets in ((key, bounds), (key + "_warped_labels", dock)) if key == "retimed" else ((key, bounds),):
            results = np.array([
                [*core_rank(v, q, b), *measure(p, q, q, b, frame_count, known=True)[2:4]]
                for v, p, q, b in zip(lex, partitions, true_words, targets, strict=True)
            ])
            measured[label] = results
            use = np.isfinite(results).all(1)
            report["arms"][label] = {
                "captions": int(use.sum()),
                "relative_velocity_sd": float(velocity(value.float().cpu().numpy(), state["offset"])),
                **paired_intervals(results[use], [r for r, flag in zip(rows, use, strict=True) if flag]),
            }
    for left, right in (("v3", "real"), ("coarse", "real"), ("v3_with_real_hands", "v3"),
                        ("real_with_v3_hands", "real"), ("bandwidth_matched_real", "real"),
                        ("bandwidth_matched_real", "v3"), ("retimed", "real"),
                        ("retimed_warped_labels", "retimed"), ("retimed_warped_labels", "v3")):
        x = measured[left] - measured[right]
        use = np.isfinite(x).all(1)
        report["paired"][f"{left}_minus_{right}"] = paired_intervals(
            x[use], [r for r, flag in zip(rows, use, strict=True) if flag])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.data, {k: [round(x, 4) for x in v["mean"]] for k, v in report["arms"].items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--repeat-cache", type=Path)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
