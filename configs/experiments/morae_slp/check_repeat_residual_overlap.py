"""Compare endpoint error structure with two references to the same caption."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.check_codec_error_transfer import descriptors, gram_alignment
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, sample
from configs.experiments.morae_slp.probe_wrist_hand_factorial import ALIGNMENT
from methods.morae_slp.decoder_subspace import readout_basis
from methods.morae_slp.retrieval import normalise
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def pairs(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[normalise(r["text"]), r["gloss"]].append(i)
    blocks = []
    for ids in groups.values():
        used = set()
        block = []
        for position, i in enumerate(ids):
            if i in used:
                continue
            signer = rows[i]["name"].split("_")[1]
            j = next((k for k in ids[position + 1:] if k not in used
                      and rows[k]["name"].split("_")[1] != signer), None)
            if j is not None:
                used.update((i, j))
                block.append((i, j))
        if block:
            blocks.append(block)
    return blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml("configs/data/csl_smplx.yaml")
    split = load_sign_smplx_split(cfg, "train")
    m = {r["name"]: r for r in split.inputs}
    data = torch.load(args.cache / "coding_examples.pt", map_location="cpu", weights_only=True)["fit"]
    groups = pairs([m[n] for n in data["names"]])
    q = data["clean"].float().numpy()
    native = data["ref"].float().numpy()
    records, pool, sources = [], [], []
    for group in groups:
        effects = []
        for i, j in group:
            pool.extend((i, j))
            a, b = [np.ascontiguousarray(native[k, :, ALIGNMENT], dtype=np.float64) for k in (i, j)]
            paired_latent = sample(q[j], fit_clock(a, b))
            effects.append((q[i] - paired_latent) / np.sqrt(2))
        records.append(np.array(effects, dtype=np.float32))
        sources.append([i for pair in group for i in pair])
    same_sentence = torch.from_numpy(np.concatenate(records))
    reference = data["residual"][pool]
    a, b = [descriptors(e) for e in (same_sentence, reference)]
    # Match plots to the same clips to avoid conflating repeats with other train captions.
    fold = np.random.default_rng(189).permutation(len(groups))
    fit, holdout = np.array_split(fold, 2)

    def covariance(index):
        gap = torch.from_numpy(np.concatenate([records[i] for i in index]))
        others = [j for i in index for j in sources[i]]
        err = data["residual"][others]
        return descriptors(gap)[0], descriptors(err)[0]

    repeat_fit, error_fit = covariance(fit)
    repeat_test, error_test = covariance(holdout)
    high_error = readout_basis(error_fit, repeat_fit, rank=16)
    high_variation = readout_basis(repeat_fit, error_fit, rank=16)
    draw = torch.Generator().manual_seed(148)
    random = torch.linalg.qr(torch.randn(high_error.shape, generator=draw)).Q
    test_power = {}
    for key, basis in (("over_error", high_error), ("over_variation", high_variation),
                       ("random", random)):
        noise, variation = [(basis.T @ s @ basis).trace().item()
                            for s in (error_test, repeat_test)]
        test_power[key] = {"fraction_coarse_error": noise / error_test.trace().item(),
                           "fraction_repeat_variation": variation / repeat_test.trace().item(),
                           "variance_ratio": variation / noise}

    record = {"split": "official train", "source": "CSL-Daily",
              "matched_clips": len(pool), "sentence_groups": len(groups),
              "pairs": len(same_sentence),
              "grid_frames": FRAMES,
              "within_sentence_rms_in_latent_units": float(same_sentence.square().mean().sqrt()),
              "coarse_rms_in_latent_units": float(reference.float().square().mean().sqrt()),
              "covariance_cosine": gram_alignment(a[0], b[0]),
              "off_diagonal_cosine": gram_alignment(a[1], b[1]),
              "temporal_spectrum_cosine": gram_alignment(a[3], b[3]),
              "repeat_lags": a[2].tolist(), "coarse_lags": b[2].tolist(),
              "cross_caption_fit_groups": len(fit), "cross_caption_check_groups": len(holdout),
              "cross_caption_subspace_metrics": test_power}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    torch.save({"over_error": high_error, "over_variation": high_variation},
               args.output.with_suffix(".pt"))
    print(record, flush=True)


if __name__ == "__main__":
    main()
