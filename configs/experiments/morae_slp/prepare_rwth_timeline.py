"""Cache Phoenix motion latents, frozen V3 caption features, and audited gloss timing."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.probe_rwth_window_readout import aligned_clips
from configs.experiments.morae_slp.probe_shared_clock import FRAMES
from configs.experiments.morae_slp.probe_v3_caption_time import token_data
from methods.morae_slp.gloss import GlossVocab
from methods.morae_slp.method import Method
from methods.morae_slp.stages import load_space
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, madis_crop
from slp.tracking.run import RunContext


def load_v3(run, output):
    cfg = load_yaml(run / "config.yaml")
    cfg["method"]["export_predictions"] = False
    model = Method(cfg, RunContext(output, 0, logging.getLogger(__name__)))
    model.load_checkpoint(run / "checkpoints/model.pt")
    return cfg, model


def timing(spans, native):
    # Collapse unannotated transitions without losing their position between occurrences.
    x = madis_crop(native)
    midframes = (np.asarray([s[2] - .5 for s in spans[:-1]])
                 + np.asarray([s[1] - .5 for s in spans[1:]])) / 2
    normalized = np.interp(midframes, x, np.linspace(0., 1., len(x)))
    partition = np.r_[0., normalized, 1.]
    lengths = np.diff(partition)
    if (lengths <= 0).any():
        return None
    return lengths.astype(np.float32)


def lexical_timing(archive, cfg, split, raw_root, rows, vocab):
    n = len(rows)
    ref = torch.full((n, FRAMES), -100, dtype=torch.long)
    boundaries = {}
    phase = (np.arange(FRAMES) + .5) / FRAMES
    for row, _, spans, native, _ in aligned_clips(archive, cfg, split, raw_root):
        duration = timing(spans, native)
        if duration is not None:
            boundaries[row["name"]] = duration
    intervals = []
    for i, row in enumerate(rows):
        tokens = vocab.encode(row["gloss"])
        duration = boundaries.get(row["name"])
        if duration is None:
            intervals.append(torch.full((len(tokens),), float("nan")))
            continue
        assignment = np.searchsorted(np.cumsum(duration), phase, side="right")
        ref[i] = tokens[assignment]
        intervals.append(torch.from_numpy(duration))
    return ref, intervals


@torch.no_grad()
def prepare_split(args, model, codec, cfg, split, vocab):
    data = load_sign_smplx_split(cfg, split)
    captions, valids, durations, latents = [], [], [], []
    order = list(range(len(data.inputs)))
    for start in range(0, len(order), 32):
        ids = order[start:start + 32]
        feats, mask, _, predicted = token_data(model, [data.inputs[i] for i in ids])
        captions.append(feats.cpu().half())
        valids.append(mask.cpu())
        durations.extend(predicted.tolist())
        if split == "train":
            poses = [torch.from_numpy(data.targets[k]) for k in ids]
            lengths = torch.tensor([len(v) for v in poses], device=model.device)
            x = pad_sequence(poses, batch_first=True).to(model.device)
            with precision_context(model.device, model.precision):
                q = codec.encode_flow(x, lengths).cpu().half()
            latents.extend(v[:len(p)].clone() for v, p in zip(q, poses, strict=True))
        if (start // 32) % 48 == 0:
            print(split, start, flush=True)
    dense, times = lexical_timing(args.archive, cfg, split, args.raw_root, data.inputs, vocab)
    longest = max(x.shape[1] for x in captions)
    text = torch.cat([F.pad(x, (0, 0, 0, longest - x.shape[1])) for x in captions])
    mask = torch.cat([F.pad(x, (0, longest - x.shape[1])) for x in valids])
    result = {"rows": data.inputs, "text": text, "valid": mask,
              "length": torch.tensor(durations), "latents": latents,
              "sequence": [vocab.encode(r["gloss"]) for r in data.inputs],
              "dense": dense, "duration": times, "vocab": vocab.tokens, "v3": str(args.v3)}
    file = args.output / f"{split}.pt"
    torch.save(result, file)
    print(file, len(dense), "clips with timing", int((dense >= 0).any(dim=1).sum()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg, model = load_v3(args.v3, args.output)
    codec, _ = load_space(args.v3 / "checkpoints/ae.pt", model.device, need_calibration=True)
    if not (torch.allclose(codec.latent_mean, model.space.latent_mean)
            and torch.allclose(codec.latent_std, model.space.latent_std)):
        raise ValueError("Autoencoder and generator use different latent calibrations")
    train = load_sign_smplx_split(cfg, "train")
    counts = Counter(x for row in train.inputs for x in row["gloss"].split())
    vocab = GlossVocab([x for x, n in counts.items() if n >= 3])
    for split in ("train", "val"):
        prepare_split(args, model, codec, cfg, split, vocab)


if __name__ == "__main__":
    main()
