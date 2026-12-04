"""Distinguish warped timing labels from missing timing information on coarse receivers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_receiver_slot_flow import (
    clock_loss,
    generate,
    inspect_clock,
    native_motion,
    pose_chart,
    score,
)
from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, joint_data
from configs.experiments.morae_slp.prepare_receiver_oof import resample, retime
from configs.experiments.morae_slp.prepare_rwth_timeline import timing
from configs.experiments.morae_slp.probe_articulated_donors import corpus_clips, standard_pose
from methods.morae_slp.receiver_slot_flow import PROXIMAL, ReceiverSlotFlow
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, madis_crop


def clock_targets(args, cfg, split, names, with_pose):
    target, real = {}, {}
    required = set(names)
    for row, _, spans, native, pose in corpus_clips(args, cfg, split):
        key = row["name"]
        if key not in required:
            continue
        d = timing(spans, native)
        if d is None:
            raise ValueError(f"Missing timing in a previously validated clip: {key}")
        target[key] = np.r_[0., np.cumsum(d)].astype(np.float32)
        if with_pose:
            real[key] = resample(madis_crop(pose))
    if set(target) != required:
        raise ValueError("Mismatched cache and audited timing metadata")
    return [target[k] for k in names], [real[k] for k in names] if with_pose else None


def pad(x):
    return pad_sequence([torch.as_tensor(y, dtype=torch.float32) for y in x],
                        batch_first=True, padding_value=1.)


def learn(x, words, target, count, updates):
    torch.manual_seed(1361)
    device = x.device
    model = ReceiverSlotFlow(count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.02,
                                  fused=device.type == "cuda")
    rng = torch.Generator(device=device).manual_seed(1037)
    for i in range(updates):
        ids = torch.randint(len(x), (48,), device=device, generator=rng)
        hide = torch.rand(len(ids), device=device, generator=rng) < .15
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, clock = model.place(x[ids], words[ids], hide)
        val = clock_loss(clock, target[ids], words[ids])
        optimizer.zero_grad(set_to_none=True)
        val.backward()
        optimizer.step()
        if (i + 1) % 300 == 0 or i + 1 == updates:
            print(i + 1, val.item(), flush=True)
    return model.eval()


def verify_transfer(args, model, val, cfg, poses, meta):
    device = next(model.parameters()).device
    stats = tuple(torch.as_tensor(q, device=device) for q in standard_pose())
    atlas = torch.cat([pose_chart(q.to(device), stats).half() for q in poses.split(512)])
    split = load_sign_smplx_split(cfg, "val")
    selected = np.arange(len(split.inputs))
    if 0 < args.clips < len(selected):
        selected = np.sort(np.random.default_rng(6546).choice(selected, args.clips, replace=False))
    expected = [r["name"] for r in split.inputs]
    if expected != val["predicted"]["names"]:
        raise ValueError("Validation manifest changed")
    ids = torch.tensor(selected)
    rows = [split.inputs[i] for i in selected]
    with np.load(meta["v3_dev"], allow_pickle=False) as f:
        raw = [f[r["name"] if r["name"] in f else r["name"].replace("/", "__")] for r in rows]
    refs = joint_data([split.targets[i] for i in selected])
    speed = dynamics_of(refs)
    args.render.mkdir(parents=True, exist_ok=True)
    results = {"data": args.data, "clips": len(rows), "split": "dev", "base_nfe": 5,
               "clock_supervision": "nominal annotation", "arms": {}}
    initial = score(args, "base", rows, raw, refs, speed, None, args.render, results)
    out = {}
    for name, fixed, blank in (("uniform", True, False), ("nominal", False, False),
                               ("nominal_no_receiver", False, True)):
        delta = generate(model, val, ids, atlas, stats, fixed=fixed, raw=True, hide_clock=blank)
        out[name] = score(args, name, rows, native_motion(raw, delta, stats),
                          refs, speed, initial, args.render, results)
    results["nominal_vs_uniform"] = paired_intervals(out["nominal"] - out["uniform"], rows)
    results["no_receiver_vs_uniform"] = paired_intervals(
        out["nominal_no_receiver"] - out["uniform"], rows)
    results["columns"] = list(results["arms"]["base"]["scores"])
    (args.render / "scores.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--dev-spans", type=Path)
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--nominal-only", action="store_true")
    p.add_argument("--render", type=Path,
                   help="Use the nominal clock for donor transfer on predicted glosses")
    p.add_argument("--clips", type=int, default=160)
    args = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    fit = torch.load(args.cache / "fit.pt", weights_only=True, map_location="cpu")
    val = torch.load(args.cache / "dev.pt", weights_only=True, map_location="cpu")
    atlas = torch.load(args.cache / "atlas.pt", weights_only=True, map_location="cpu")
    words_n = max(atlas["vocab"].values()) + 1
    train_track, _ = clock_targets(args, cfg, "train", fit["names"], False)
    names = val["v3"]["known"]["names"]
    manual, truth = clock_targets(args, cfg, "val", names, True)
    rows = load_sign_smplx_split(cfg, "val").inputs
    from_receiver = {}
    for tag, v in val.items():
        states = v["source"][v["known_ids"]].float().numpy()
        from_receiver[tag] = pad([retime(x, y, t)[1] for x, y, t in zip(states, truth, manual, strict=True)])
    report = {"data": args.data, "train": len(train_track), "updates": args.updates,
              "annotations": "same IDs and timestamp provenance", "arms": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for label, target in (("nominal", pad(train_track)), ("warped", fit["bounds"])):
        if args.nominal_only and label != "nominal":
            continue
        print(label, flush=True)
        model = learn(fit["coarse"][..., PROXIMAL].float().to(dev), fit["words"].to(dev),
                      target.to(dev), words_n, args.updates)
        report["arms"][label] = {}
        for tag, v in val.items():
            official = [rows[i] for i in v["known_ids"]]
            report["arms"][label][tag] = {
                "nominal": inspect_clock(model, v, official, dev),
                "warped": inspect_clock(model, v | {"bounds": from_receiver[tag]}, official, dev),
            }
        (args.output).write_text(json.dumps(report, indent=2) + "\n")
        print(label, {r: {t: s["arms"] for t, s in q.items()}
                      for r, q in report["arms"][label].items()}, flush=True)
        if label == "nominal":
            torch.save(model.state_dict(), args.output.with_suffix(".nominal.pt"))
            if args.render:
                meta = json.loads((args.cache / "data.json").read_text())
                verify_transfer(args, model, val["v3"], cfg, atlas["poses"], meta)


if __name__ == "__main__":
    main()
