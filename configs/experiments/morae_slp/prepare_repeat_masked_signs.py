"""Prepare central-sign masks and independent realized features from CSL-Daily."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from configs.experiments.morae_slp.probe_articulated_donors import csl_clips, standard_pose
from configs.experiments.morae_slp.probe_rwth_masked_prediction import (
    MAX_TOKENS,
    SIDE_FRAMES,
    TARGET_FRAMES,
    TEXT_MODEL,
)
from configs.experiments.morae_slp.probe_shared_clock import sample
from methods.morae_slp.decoder_subspace import distance_signature
from methods.morae_slp.receiver_slot_flow import hand_chart
from methods.morae_slp.retrieval import normalise
from methods.morae_slp.stages import load_space
from methods.morae_slp.text import TextEncoder
from slp import geometry as G
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss


def stable_caption_pool(cfg, limit):
    fit = load_sign_smplx_split(cfg, "train")
    text = sorted({normalise(r["text"]) for r in fit.inputs})
    rng = np.random.default_rng(5053)
    return set(rng.choice(text, min(limit, len(text)), replace=False))


def selected_examples(args):
    cfg = load_yaml("configs/data/csl_smplx.yaml")
    pool = stable_caption_pool(cfg, args.train_captions)
    targets, context, rows, texts = [], [], [], {}
    for tag, path in (("train", args.train_spans), ("val", args.dev_spans)):
        for line, signer, spans, _, pose in csl_clips(cfg, tag, path):
            caption = normalise(line["text"])
            if tag == "train" and caption not in pool:
                continue
            name = line["name"]
            for index in range(1, len(spans) - 1):
                left, center, right = spans[index - 1:index + 2]
                if min(hi - lo for _, lo, hi in (left, center, right)) < 4:
                    continue
                # Reject windows whose adjacent poses could contain any center frame.
                before = np.linspace(left[1], (left[1] + left[2] - 1) // 2, SIDE_FRAMES)
                after = np.linspace((right[1] + right[2]) // 2, right[2] - 1, SIDE_FRAMES)
                cut = np.linspace(center[1], center[2] - 1, TARGET_FRAMES)
                targets.append(sample(pose, cut).astype(np.float16))
                context.append(sample(pose, np.r_[before, after]).astype(np.float16))
                rows.append({"name": name, "split": tag, "signer": signer,
                             "caption": caption, "text_key": f"{tag}/{caption}",
                             "word": center[0], "transcript": line["gloss"],
                             "context": [left[0], right[0]], "index": index,
                             "duration": center[2] - center[1],
                             "ordinal": (index + .5) / len(spans)})
                texts[f"{tag}/{caption}"] = line["text"]
        print(tag, "cumulative masked occurrences", len(rows), flush=True)
    return rows, torch.from_numpy(np.stack(targets)), torch.from_numpy(np.stack(context)), texts


def landmarks(rig, q, stats):
    wrist, tip = rig.positions(q)
    points = torch.cat((torch.zeros_like(tip[:, :, :1]), tip), dim=2)
    ratio = distance_signature(points)
    left, right = torch.triu_indices(6, 6, offset=1, device=q.device)
    shape = ratio[..., left, right].reshape(len(q), TARGET_FRAMES, 30)
    rot = G.quat_to_matrix(hand_chart(q, stats)[..., :2, :])
    orientation = G.matrix_to_6d(rot).reshape(len(q), TARGET_FRAMES, 12)
    path = wrist.reshape(len(q), TARGET_FRAMES, 6) / 20
    return torch.cat((shape, orientation, path), dim=-1)


@torch.inference_mode()
def prepare(args, device):
    rows, poses, context, text_by_clip = selected_examples(args)
    encoder = TextEncoder("mbart", TEXT_MODEL, MAX_TOKENS).to(device).eval()
    f, mask = [], []
    texts = list(text_by_clip.values())
    for offset in range(0, len(texts), 64):
        caps = texts[offset:offset + 64]
        lang = torch.ones(len(caps), dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            feat, support = encoder(caps, lang)
        pad = MAX_TOKENS - feat.shape[1]
        f.append(F.pad(feat.cpu().half(), (0, 0, 0, pad)))
        mask.append(F.pad(support.cpu(), (0, pad)))
    del encoder
    rig = SigningEndpointLoss(None).to(device).eval()
    stats = tuple(torch.as_tensor(x, device=device) for x in standard_pose())
    teacher, _ = load_space(args.teacher, device)
    if teacher.kind != "jepa":
        raise ValueError("Expected a frozen Sign-JEPA encoder")
    geo, ssl = [], []
    for v in poses.split(128):
        x = v.to(device).float()
        geo.append(landmarks(rig, x, stats).cpu().half())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = teacher.features(x, torch.full((len(v),), TARGET_FRAMES, device=device))
        ssl.append(h.reshape(len(v), 4, 3, -1).mean(2).flatten(1).cpu().half())
    ids = {n: i for i, n in enumerate(text_by_clip)}
    index = torch.tensor([ids[r["text_key"]] for r in rows])
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    bank = {"rows": rows, "pose": poses, "context": context, "clips": index, "text": torch.cat(f),
            "valid": torch.cat(mask), "teacher": torch.cat(ssl), "geometry": torch.cat(geo),
            "teacher_checkpoint": str(args.teacher)}
    torch.save(bank, args.cache)
    info = {"train_captions": args.train_captions, "caption_count": len(ids),
            "occurrences": len(rows), "frames_per_side": SIDE_FRAMES,
            "target_frames": TARGET_FRAMES, "teacher": str(args.teacher)}
    args.cache.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-spans", type=Path, required=True)
    p.add_argument("--dev-spans", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--train-captions", type=int, default=1800)
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare(args, torch.device("cuda" if torch.cuda.is_available() else "cpu"))


if __name__ == "__main__":
    main()
