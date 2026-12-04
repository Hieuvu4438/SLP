"""Test lexical information in motion targets with the center sign entirely masked."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.probe_rwth_window_readout import aligned_clips
from configs.experiments.morae_slp.probe_shared_clock import sample
from methods.morae_slp.stages import load_space
from methods.morae_slp.text import TextEncoder
from slp.config import load_yaml

TEXT_MODEL = "third_party/SOKE/deps/mbart-h2s-csl-phoenix"
TARGET_FRAMES = 12
SIDE_FRAMES = 8
MAX_TOKENS = 48
CONTEXT_FRAMES = 2 * SIDE_FRAMES


def collect(archive, raw_root):
    cfg = load_yaml("configs/data/phoenix_smplx.yaml")
    rows, poses, text_by_clip, context_pose = [], [], {}, []
    for split in ("train", "val"):
        for row, signer, spans, native, pose in aligned_clips(archive, cfg, split, raw_root):
            indices = [np.flatnonzero((native >= lo) & (native < hi)) for _, lo, hi in spans]
            words = [word for word, _, _ in spans]
            for j in range(1, len(spans) - 1):
                left, center, right = indices[j - 1:j + 2]
                if min(map(len, (left, center, right))) < 3:
                    continue
                # Retain the half of each neighboring sign farthest from the target.
                # No target frames or target-dependent velocities enter the predictor.
                left_end = left[(len(left) - 1) // 2]
                right_start = right[len(right) // 2]
                before = sample(pose, np.linspace(left[0], left_end, SIDE_FRAMES))
                after = sample(pose, np.linspace(right_start, right[-1], SIDE_FRAMES))
                target = sample(pose, np.linspace(center[0], center[-1], TARGET_FRAMES))
                name = row["name"]
                text_by_clip[name] = row["text"]
                rows.append({"name": name, "split": split, "signer": signer, "word": words[j],
                             "transcript": " ".join(words), "context": words[j - 1:j + 2:2],
                             "index": j, "ordinal": (j + .5) / len(words)})
                poses.append(target)
                context_pose.append(np.concatenate((before, after)))
        print(split, "cumulative occurrences", len(rows), flush=True)
    return (rows, torch.tensor(np.stack(poses, dtype=np.float32)),
            torch.tensor(np.stack(context_pose, dtype=np.float32)), text_by_clip)


@torch.inference_mode()
def prepare(args, device):
    rows, poses, context, text_by_clip = collect(args.archive, args.raw_root)
    encoder = TextEncoder("mbart", TEXT_MODEL, MAX_TOKENS).to(device).eval()
    texts = list(text_by_clip.values())
    f, mask = [], []
    for start in range(0, len(texts), 48):
        captions = texts[start:start + 48]
        lang = torch.zeros(len(captions), dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            feat, valid = encoder(captions, lang)
        padding = MAX_TOKENS - feat.shape[1]
        f.append(torch.nn.functional.pad(feat.half().cpu(), (0, 0, 0, padding)))
        mask.append(torch.nn.functional.pad(valid.cpu(), (0, padding)))
    del encoder
    print("encoded captions", len(texts), flush=True)
    teacher, _ = load_space(args.teacher, device)
    if teacher.kind != "jepa":
        raise ValueError("Expected Sign-JEPA teacher")
    target = []
    for block in poses.split(128):
        h = teacher.features(block.to(device),
                             torch.full((len(block),), TARGET_FRAMES, device=device))
        # Average each interval separately so the auxiliary retains within-sign order.
        target.append(h.reshape(len(block), 4, 3, -1).mean(2).flatten(1).half().cpu())
    clip_index = {name: i for i, name in enumerate(text_by_clip)}
    row_index = torch.tensor([clip_index[r["name"]] for r in rows])
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": rows, "pose": poses, "context": context, "clips": row_index,
                "text": torch.cat(f), "valid": torch.cat(mask), "teacher": torch.cat(target),
                "captions": texts, "teacher_checkpoint": str(args.teacher)}, args.cache)
    print("wrote", args.cache, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare(args, device)


if __name__ == "__main__":
    main()
