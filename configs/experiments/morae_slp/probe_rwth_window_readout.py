"""Read aligned gloss windows using train prototypes from other signers and contexts."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments, gloss_segments
from configs.experiments.morae_slp.probe_lexical_alignment import VIEW
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, PHASE, fit_clock, sample
from configs.experiments.morae_slp.probe_wrist_hand_factorial import ALIGNMENT
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def aligned_clips(archive, cfg, split, raw_root):
    tag = {"train": "train", "val": "dev"}[split]
    d = load_sign_smplx_split(cfg, split)
    d.targets.crop = False
    with gzip.open(Path(cfg["data"]["root"]) / f"phoenix14t.{tag}", "rb") as f:
        signers = {r["name"]: r["signer"] for r in pickle.load(f)}
    labels, frames = alignments(archive, tag)
    for i, row in enumerate(d.inputs):
        name = row["name"]
        frame_list = sorted(frames.get(name, []))
        if not frame_list or any(k != j for j, (k, _) in enumerate(frame_list, 1)):
            continue
        transcript = row["gloss"].split()
        spans = gloss_segments(frame_list, labels)
        if [x[0] for x in spans] != transcript:
            continue
        files = sorted((raw_root / name).glob("images*.pkl"))
        native = np.array([int(p.stem.removeprefix("images")) - 1 for p in files])
        pose = d.targets[i]
        if (len(native) != len(pose) or not len(native)
                or native.min() < 0 or native.max() >= len(frame_list)):
            continue
        yield row, signers[name], spans, native, pose


def windows(archive, cfg, split, raw_root, generated=None):
    for row, signer, spans, native, pose in aligned_clips(archive, cfg, split, raw_root):
        name = row["name"]
        transcript = [span[0] for span in spans]
        output = None
        if generated is not None:
            output = generated.get(name, generated.get(name.replace("/", "__")))
            if output is None:
                continue
            x, y = [sample(p, np.linspace(0, len(p) - 1, FRAMES))[:, ALIGNMENT]
                    for p in (pose, output)]
            warp = fit_clock(x, y)
        for j in range(1, len(transcript) - 1):
            gloss, a, b = spans[j]
            subset = np.flatnonzero((native >= a) & (native < b))
            if len(subset) < 3:
                continue
            span = subset[-1] - subset[0]
            left, right = subset[0], len(pose) - 1 - subset[-1]
            if max(left, right) <= span:
                continue
            far = 0 if left > right else len(pose) - 1 - span
            middle = (j + .5) * (len(pose) - 1) / len(transcript)
            ordinal = np.clip(middle - span / 2, 0, len(pose) - 1 - span)
            samples = [sample(pose, np.linspace(start, start + span, 12)).astype(np.float32)
                       for start in (subset[0], ordinal, far)]
            if output is not None:
                phase = np.linspace(subset[0], subset[-1], 12) / (len(pose) - 1)
                matched = np.interp(phase * PHASE[-1], PHASE, warp) / PHASE[-1]
                samples.extend(sample(output, ticks * (len(output) - 1))
                               for ticks in (phase, matched))
            yield name, signer, (transcript[j-1], transcript[j+1]), gloss, samples


def readouts(views, gallery, metrics):
    size = min(map(len, gallery.values()))
    # Match the prototype count under every lexical alternative.
    proto = np.stack([np.mean(gallery[g][:min(size, 24)], axis=0) for g in gallery])
    results = []
    for sl in metrics:
        for query in views:
            error = np.square(proto[:, :, sl] - query[None, :, sl]).mean(axis=(1, 2))
            results.append(error[0] < error[1:].min())
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--generation", type=Path)
    a = p.parse_args()
    cfg = load_yaml("configs/data/phoenix_smplx.yaml")
    bank, words_by_context = defaultdict(list), defaultdict(set)
    for _, person, ctx, word, poses in windows(a.archive, cfg, "train", a.raw_root):
        bank[word].append((person, ctx, poses[0]))
        words_by_context[ctx].add(word)
    rng = np.random.default_rng(2019)
    for rows in bank.values():
        rng.shuffle(rows)
    votes = defaultdict(list)
    generated = None
    if a.generation:
        with np.load(a.generation, allow_pickle=False) as file:
            generated = dict(file)
    chance = []
    n_spans = 0
    for name, person, ctx, correct, poses in windows(a.archive, cfg, "val", a.raw_root, generated):
        n_spans += 1
        candidates = [correct, *sorted(words_by_context[ctx] - {correct})]
        if len(candidates) < 2:
            continue
        entries = {}
        for word in candidates:
            others = [pose for signer, context, pose in bank[word]
                      if signer != person and context != ctx]
            if len(others) >= 5:
                entries[word] = others
        if correct not in entries or len(entries) < 2:
            continue
        row = readouts(poses, entries, (VIEW["body"], VIEW["fingers"], VIEW["full"]))
        votes[name].append(row)
        chance.append(1 / len(entries))
    count = np.array([len(rows) for rows in votes.values()])
    sums = np.stack([np.sum(rows, axis=0) for rows in votes.values()])
    draw = rng.integers(len(count), size=(5000, len(count)))
    boot = sums[draw].sum(axis=1) / count[draw].sum(axis=1)[:, None]
    timing = ["aligned", "ordinal", "shifted"]
    if generated is not None:
        timing.extend(("generated_same_phase", "generated_arm_warp"))
    n = len(timing)
    aligned = boot[:, ::n]
    result = {"dev_spans": n_spans, "valid_spans": int(count.sum()), "clips": len(count),
              "generation": str(a.generation) if generated is not None else None,
              "average_uniform_chance": float(np.mean(chance)),
              "columns": [f"{part}_{window}" for part in ("body", "fingers", "full")
                          for window in timing],
              "accuracy": (sums.sum(axis=0) / count.sum()).tolist(),
              "ci95": np.percentile(boot, [2.5, 97.5], axis=0).tolist(),
              "aligned_minus_ordinal_ci95": np.percentile(aligned - boot[:, 1::n],
                                                           [2.5, 97.5], axis=0).tolist(),
              "aligned_minus_shifted_ci95": np.percentile(aligned - boot[:, 2::n],
                                                           [2.5, 97.5], axis=0).tolist(),
              "fingers_minus_body_aligned_ci95": np.percentile(aligned[:, 1] - aligned[:, 0],
                                                                [2.5, 97.5]).tolist()}
    if generated is not None:
        result["generated_warp_minus_phase_ci95"] = np.percentile(
            boot[:, 4::n] - boot[:, 3::n], [2.5, 97.5], axis=0
        ).tolist()
        result["generated_warp_minus_real_ci95"] = np.percentile(
            boot[:, 4::n] - aligned, [2.5, 97.5], axis=0
        ).tolist()
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
