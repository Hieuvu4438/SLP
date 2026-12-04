"""Transfer a trained hand field to V3 at a fixed total of five evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_receiver_slot_flow import generate, native_motion, pose_chart, score
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, gloss_error, joint_data
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import generate as generate_v3_timeline
from configs.experiments.morae_slp.prepare_receiver_oof import atlas, lookup, padded, resample
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import ReceiverSlotFlow
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def make_donors(plans_path, rows, coarse, corpus, vocabulary):
    plans = dict(line.split(":", 1) for line in plans_path.read_text().splitlines())
    word_case = {k.casefold(): k for k in vocabulary}
    resampled = [resample(x) for x in coarse]
    info = []
    for row, raw, p in zip(rows, coarse, resampled, strict=True):
        key = row["name"]
        words = [word_case.get(w.casefold(), w) for w in plans[key].split()] or ["<unk>"]
        donors = lookup(corpus, words, p, len(raw), row)
        info.append({"name": key, "words": words, "donor": donors})
    return {"source": torch.from_numpy(np.stack(resampled)).half(), "predicted": padded(info, vocabulary)}


def compare_reference(path, rows, fresh):
    errors = []
    lengths = []
    with np.load(path, allow_pickle=False) as files:
        for row, p in zip(rows, fresh, strict=True):
            key = row["name"]
            old = files[key if key in files else key.replace("/", "__")]
            lengths.append(abs(len(old) - len(p)))
            if old.shape == p.shape:
                errors.append(float(np.abs(old - p).mean()))
    return {"same_length": not any(lengths), "same_length_clips": len(errors),
            "mean_absolute_frames_delta": float(np.mean(lengths)), "max_absolute_frames_delta": max(lengths),
            "mean_feature_difference": float(np.mean(errors)) if errors else None,
            "max_clip_feature_difference": max(errors, default=None)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--weights", type=Path, nargs="+", default=[])
    p.add_argument("--readers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--timeline-val", type=Path, help="Reproduce the standalone V3 timeline sampler")
    p.add_argument("--clips", type=int, default=160, help="Use 0 for the complete dev split")
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--receiver-steps", type=int, choices=(3, 4), default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    if len({a.stem for a in args.weights}) != len(args.weights):
        raise ValueError("The hand checkpoints must have distinct names")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    ids = np.arange(len(val.inputs))
    if 0 < args.clips < len(ids):
        ids = np.sort(np.random.default_rng(6546).choice(ids, args.clips, replace=False))
    rows = [val.inputs[i] for i in ids]
    _, model = load_v3(args.run, args.output)
    model.sampler.update({"solver": "euler", "cfg_scale": 1., "temperature": args.temperature})
    device = model.device
    hand_steps = 5 - args.receiver_steps
    if args.timeline_val is None:
        model.sampler["steps"] = args.receiver_steps
        coarse = model.predict(rows)
        model.sampler["steps"] = 5
        direct = model.predict(rows)
    else:
        cache = torch.load(args.timeline_val, weights_only=True, map_location="cpu")
        if [r["name"] for r in cache["rows"]] != [r["name"] for r in val.inputs] or cache["v3"] != str(args.run):
            raise ValueError("The timeline cache must belong to the same manifest and V3 run")
        selected = {k: cache[k][ids].to(device) for k in ("text", "valid", "length")}
        selected["rows"] = rows
        coarse, direct = [generate_v3_timeline(model, selected, None, None, n, 32, args.temperature)
                          for n in (args.receiver_steps, 5)]
    del model
    if list(map(len, coarse)) != list(map(len, direct)):
        raise ValueError("Changing steps altered the duration predictor")
    meta = json.loads((args.cache / "data.json").read_text())
    anchor = compare_reference(meta["v3_dev"], rows, direct)
    bank = torch.load(args.cache / "atlas.pt", weights_only=True, mmap=True)
    labels = bank["vocab"]
    corpus = atlas(args, cfg, {r["name"]: int(f) for r, f in zip(train.inputs, input_folds(train.inputs), strict=True)})
    # Atlas ordinals were used to fit all hand fields. Check the version before reusing them.
    if not torch.equal(torch.from_numpy(corpus[0]).half(), bank["poses"]):
        raise ValueError("Rebuilt donor library disagrees with the training atlas")
    receiver = make_donors(args.plans, rows, coarse, corpus, labels)
    del corpus
    stats = tuple(torch.as_tensor(a, device=device) for a in standard_pose())
    quats = pose_chart(bank["poses"].to(device), stats).half()
    count = max(labels.values()) + 1
    refs = joint_data([val.targets[i] for i in ids])
    ref_speed = dynamics_of(refs)
    record = {"data": args.data, "clips": len(rows), "v3_sampler": "Euler, CFG 1",
              "timeline_cache": str(args.timeline_val) if args.timeline_val else None,
              "temperature": args.temperature, "reference_archive_check": anchor,
              "base_nfe": 5, "receiver_nfe": args.receiver_steps, "hand_nfe": hand_steps,
              "donor_uses_only_receiver": True, "arms": {}}
    print(args.data, anchor, flush=True)
    true_rows, dev_rows = {"rows": train.inputs}, {"rows": rows}
    a = score(args, "v3_five", rows, direct, refs, ref_speed, None, args.output, record)
    record["arms"]["v3_five"]["ctc_wer"] = gloss_error(device, direct, true_rows, dev_rows, args.readers)
    receiver_name = "v3_three" if args.receiver_steps == 3 else "v3_four"
    b = score(args, receiver_name, rows, coarse, refs, ref_speed, a, args.output, record)
    record["arms"][receiver_name]["ctc_wer"] = gloss_error(device, coarse, true_rows, dev_rows, args.readers)
    ids = torch.arange(len(rows))
    delta = generate(None, receiver, ids, quats, stats, fixed=True, raw=True)
    donor = native_motion(coarse, delta, stats)
    scores = {"direct_donor": score(args, "direct_donor", rows, donor, refs, ref_speed, a, args.output, record)}
    record["arms"]["direct_donor"]["ctc_wer"] = gloss_error(device, donor, true_rows, dev_rows, args.readers)
    print("direct_donor CTC", record["arms"]["direct_donor"]["ctc_wer"], flush=True)
    for weight in args.weights:
        field = ReceiverSlotFlow(count).to(device).eval()
        field.load_state_dict(torch.load(weight, weights_only=True, map_location=device))
        name = weight.stem
        d = generate(field, receiver, ids, quats, stats, fixed=True, raw=False, steps=hand_steps)
        poses = native_motion(coarse, d, stats)
        scores[name] = score(args, name, rows, poses, refs, ref_speed, a, args.output, record)
        record["arms"][name]["ctc_wer"] = gloss_error(device, poses, true_rows, dev_rows, args.readers)
        print(name, "CTC", record["arms"][name]["ctc_wer"], flush=True)
    record["vs_receiver"] = {k: paired_intervals(v - b, rows) for k, v in scores.items()}
    record["vs_direct_donor"] = {k: paired_intervals(v - scores["direct_donor"], rows)
                                 for k, v in scores.items() if k != "direct_donor"}
    (args.output / "scores.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
