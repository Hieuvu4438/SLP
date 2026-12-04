"""Cache native V3 motion latents and the frozen caption features for anchor-set tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.pilot_segmental_grounding import partition
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3, timing
from configs.experiments.morae_slp.probe_articulated_donors import corpus_clips
from configs.experiments.morae_slp.probe_v3_caption_time import token_data
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def padded_tokens(blocks, masks):
    length = max(x.shape[1] for x in blocks)
    return (torch.cat([F.pad(x, (0, 0, 0, length - x.shape[1])) for x in blocks]),
            torch.cat([F.pad(x, (0, length - x.shape[1])) for x in masks]))


@torch.inference_mode()
def captions(model, rows):
    order = list(dict.fromkeys((r["text"], r["lang"]) for r in rows))
    inverse = {value: i for i, value in enumerate(order)}
    unique = [dict(text=text, lang=lang) for text, lang in order]
    tokens, masks, languages, predicted = [], [], [], []
    for begin in range(0, len(unique), 48):
        x, valid, lang, length = token_data(model, unique[begin:begin + 48])
        tokens.append(x.cpu().half())
        masks.append(valid.cpu())
        languages.append(lang.cpu())
        predicted.append(torch.as_tensor(length, dtype=torch.long))
    text, valid = padded_tokens(tokens, masks)
    index = torch.tensor([inverse[r["text"], r["lang"]] for r in rows])
    return {"text": text, "valid": valid, "index": index,
            "lang": torch.cat(languages)[index], "length": torch.cat(predicted)[index]}


@torch.inference_mode()
def motion(model, split, ids):
    poses = [torch.from_numpy(split.targets[i]) for i in ids]
    order = sorted(range(len(poses)), key=lambda i: len(poses[i]))
    outputs = [None] * len(poses)
    for number, batch in enumerate(torch.tensor(order).split(24)):
        raw = [poses[i] for i in batch]
        lengths = torch.tensor([len(x) for x in raw], device=model.device)
        value = pad_sequence(raw, batch_first=True).to(model.device)
        with precision_context(model.device, model.precision):
            encoded = model.space.encode_flow(value, lengths).cpu().half()
        for idx, t, x in zip(batch.tolist(), lengths.tolist(), encoded, strict=True):
            outputs[idx] = x[:t].contiguous().clone()
        if number % 100 == 0:
            print("native latents", min((number + 1) * 24, len(order)), len(order), flush=True)
    return outputs


def write_cache(path, value):
    temp = path.with_suffix(".partial.pt")
    torch.save(value, temp)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--receiver", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    fit = load_sign_smplx_split(cfg, "train")
    dev = load_sign_smplx_split(cfg, "val")
    folds = {r["name"]: int(f) for r, f in zip(fit.inputs, input_folds(fit.inputs), strict=True)}
    bank = torch.load(args.receiver / "fit.pt", weights_only=True, mmap=True)
    vocab = torch.load(args.receiver / "atlas.pt", weights_only=True, mmap=True)["vocab"]
    selected, calibration = partition(bank["names"], fit.inputs, dev.inputs)
    use = {bank["names"][i] for i in (*selected, *calibration)}
    train_names = {bank["names"][i] for i in selected}
    ids = [i for i, r in enumerate(fit.inputs) if r["name"] in use]
    rows = [dict(fit.inputs[i]) for i in ids]
    _, model = load_v3(args.run, args.output)
    print("frozen caption features", len(rows), flush=True)
    train_text = captions(model, rows)
    dev_text = captions(model, dev.inputs)
    write_cache(args.output / "val.pt", {"rows": dev.inputs, **dev_text})
    latent = motion(model, fit, ids)
    print("original occurrence timing", flush=True)
    times = {}
    for row, _, spans, native, _ in corpus_clips(args, cfg, "train"):
        if row["name"] in use:
            durations = timing(spans, native)
            if durations is not None:
                times[row["name"]] = torch.from_numpy(durations)
    if set(times) != use:
        raise ValueError("Native timing does not match the aligned hand cohort")
    sequence = [torch.tensor([vocab.get(w, 1) for w in r["gloss"].split()]) for r in rows]
    if any(len(w) != len(times[r["name"]]) for w, r in zip(sequence, rows, strict=True)):
        raise ValueError("Aligned timing and gloss count differ")
    archive = {"rows": rows, **train_text, "latents": latent, "sequence": sequence,
               "duration": [times[r["name"]] for r in rows],
               "fold": torch.tensor([folds[r["name"]] for r in rows]),
               "fit": torch.tensor([r["name"] in train_names for r in rows]), "vocab": vocab}
    write_cache(args.output / "train.pt", archive)
    report = {"data": args.data, "run": str(args.run), "fit": len(train_names), "calibration": len(calibration),
              "dev": len(dev.inputs), "unique_fit_and_calibration_captions": len(train_text["text"]),
              "native_motion_frames": sum(len(x) for x in latent)}
    (args.output / "cache.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
