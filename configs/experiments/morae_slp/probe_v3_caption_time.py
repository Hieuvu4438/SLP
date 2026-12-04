"""Intervene on one caption-conditioned field along actual V3 trajectories."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.probe_wrist_hand_factorial import (
    FINGERS,
    global_wrist,
    matched_reference,
)
from methods.morae_slp.data import text_input, valid_frames
from methods.morae_slp.flow import to_target, to_velocity
from methods.morae_slp.method import Method
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats
from slp.tracking.run import RunContext

FIELDS = ("close", "far", "null")
METRICS = ("palm_error_degrees", "finger_rotvec_mse", "upper_arm_rotvec_mse",
           "palm_change_degrees", "finger_change_mse", "upper_arm_change_mse")
TIMES = torch.linspace(0., 1., 6).tolist()


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def tokens(x):
    text = " ".join(x.casefold().split())
    if re.search(r"[㐀-鿿]", text):
        return set(zip(text, text[1:]))
    return set(re.findall(r"\w+", text))


def contrast_pairs(rows, lengths):
    captions = [tokens(r["text"]) for r in rows]
    gloss = [set((r.get("gloss") or "").split()) for r in rows]
    cells = {key: [] for key in FIELDS[:2]}
    for i, r in enumerate(rows):
        candidates = [
            j for j in range(len(rows)) if r["text"] != rows[j]["text"]
            and (not gloss[i] or gloss[i] != gloss[j])
        ]
        if not candidates:
            raise ValueError("The cohort has no different eligible caption")
        candidates.sort(key=lambda j: (abs(np.log(lengths[i] / lengths[j])), j))
        pool = candidates[:min(24, len(candidates))]
        cells["close"].append(max(pool, key=lambda j: similarity(captions[i], captions[j])))
        cells["far"].append(min(pool, key=lambda j: similarity(captions[i], captions[j])))
    return cells, {
        k: float(np.mean([similarity(captions[i], captions[j]) for i, j in enumerate(idx)]))
        for k, idx in cells.items()
    }


def lexical_pairs(rows):
    """Find disjoint corpus pairs with one substitution in the gloss annotation."""
    bank = defaultdict(list)
    gloss = [tuple((row.get("gloss") or "").split()) for row in rows]
    for i, seq in enumerate(gloss):
        for j in range(len(seq)):
            bank[seq[:j] + (None,) + seq[j + 1:]].append(i)
    edges = {(i, j) for values in bank.values() for i, j in combinations(values, 2)
             if gloss[i] != gloss[j] and rows[i]["text"] != rows[j]["text"]}
    used, pairs = set(), []
    for i, j in sorted(edges, key=lambda pair: (-len(gloss[pair[0]]), *pair)):
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update((i, j))
    return pairs, len(edges)


@torch.inference_mode()
def token_data(model, rows):
    txt, lang = zip(*(text_input(row) for row in rows), strict=True)
    lang = torch.tensor(lang, device=model.device)
    with precision_context(model.device, model.precision):
        features, valid = model.gen.text(list(txt), lang)
        length = model.gen.duration(features, valid, lang).float() + model.duration_bias
        s = model.sampler
        length = length.clamp(math.log(s["min_frames"]), math.log(s["max_frames"]))
        return features, valid, lang, length.exp().round().long().cpu().numpy()


@torch.inference_mode()
def run_block(model, data, rows, ids, lengths, peers, rollout_keys):
    device = model.device
    n = len(ids)
    feature, caption_valid, langs, _ = data
    lens = lengths[ids].tolist()
    length = torch.as_tensor(lens, device=device)
    keep = valid_frames(length, max(lens))
    noise = model._noise([f"{int(langs[i])}/{rows[i]['name']}" for i in ids], lens)
    origin = noise * model.sampler["temperature"]
    available = {"true": ids, "null": ids}
    available.update({k: np.array(v)[ids] for k, v in peers.items()})
    with precision_context(device, model.precision):
        conditions = {
            k: model.gen.dit.condition(feature[ix], caption_valid[ix], langs[ids],
                                       torch.full((n,), k == "null", device=device))
            for k, ix in available.items()
        }

    def predict(state, step, tag):
        tick = state.new_full((n,), TIMES[step])
        with precision_context(device, model.precision):
            output = model.gen.dit(state, tick, keep, conditions[tag]).float()
        return tick, output

    def advance(state, tick, value, step):
        velocity = to_velocity(value, state, tick, model.prediction)
        return (state + (TIMES[step + 1] - TIMES[step]) * velocity) * keep[..., None]

    def decode(q):
        with torch.autocast(device.type, enabled=False):
            x = model.space.decode_flow(q.float(), length).cpu().numpy()
        return [row[:k].copy() for row, k in zip(x, lens, strict=True)]

    states = [origin]
    estimates = {}
    for step in range(5):
        current = states[-1]
        for tag in ("true", *FIELDS):
            tick, output = predict(current, step, tag)
            estimates[tag, step] = decode(to_target(output, current, tick, model.prediction))
            if tag == "true":
                next_state = advance(current, tick, output, step)
        states.append(next_state)
    completed = {"true": decode(states[-1])}
    for tag, step in rollout_keys:
        state = states[step]
        for j in range(step, 5):
            tick, output = predict(state, j, tag if j == step else "true")
            state = advance(state, tick, output, j)
        completed[f"{tag}_{step}"] = decode(state)
    return estimates, completed


def angular(a: Rotation, b: Rotation):
    return float(np.degrees((a.inv() * b).magnitude()).mean())


def score(sample, baseline, ref, mean, std):
    p, q, y = [x * std + mean for x in (sample, baseline, ref)]
    palms_p, palms_q, palms_y = [[global_wrist(x, side)[1] for side in range(2)]
                                  for x in (p, q, y)]
    palm_error = np.mean([angular(a, b) for a, b in zip(palms_p, palms_y, strict=True)])
    palm_change = np.mean([angular(a, b) for a, b in zip(palms_p, palms_q, strict=True)])
    # Read fingers in the local rig coordinates. No Procrustes fit or finger alignment.
    return [palm_error, np.mean((sample[:, FINGERS] - ref[:, FINGERS])**2),
            np.mean((sample[:, 12:24] - ref[:, 12:24])**2),
            palm_change, np.mean((sample[:, FINGERS] - baseline[:, FINGERS])**2),
            np.mean((sample[:, 12:24] - baseline[:, 12:24])**2)]


def comparison(samples, baseline, target, rows, mean, std):
    values = np.array([score(p, b, y, mean, std)
                       for p, b, y in zip(samples, baseline, target, strict=True)])
    anchor = np.array([score(b, b, y, mean, std)
                       for b, y in zip(baseline, target, strict=True)])
    return paired_intervals(np.column_stack((values[:, :3] - anchor[:, :3],
                                            values[:, 3:])), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--clips", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lexical", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(args.run / "config.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    if args.lexical:
        pairs, candidates = lexical_pairs(dev.inputs)
        if not pairs:
            raise ValueError("No dev pairs with one gloss substitution")
        selected = [i for pair in pairs for i in pair]
    else:
        selected = sorted(np.random.default_rng(619).choice(len(dev.inputs), args.clips,
                                                            replace=False))
    rows, ref = [dev.inputs[i] for i in selected], [dev.targets[i] for i in selected]
    bootstrap_rows = ([{"text": str(i // 2)} for i in range(len(rows))]
                      if args.lexical else rows)
    cfg["method"]["sampler"].update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                                    decoder="mean", temperature=args.temperature)
    cfg["method"]["export_predictions"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    model = Method(cfg, RunContext(args.output, args.seed, logging.getLogger("caption_time")))
    model.load_checkpoint(args.run / "checkpoints/model.pt")
    if model.memory_args:
        raise ValueError("Caption interventions expect a text-only checkpoint")
    conditioning = token_data(model, rows)
    lengths = conditioning[-1]
    peers, overlap = contrast_pairs(rows, lengths)
    if args.lexical:
        peers["close"] = [i ^ 1 for i in range(len(rows))]
        ts = [tokens(r["text"]) for r in rows]
        overlap["close"] = float(np.mean([similarity(ts[i], ts[j])
                                          for i, j in enumerate(peers["close"])]))
    rollout_keys = [(kind, step) for kind in ("close", "null") for step in range(5)]
    estimates, final = {}, {}
    for start in range(0, len(rows), 12):
        ids = np.arange(start, min(len(rows), start + 12))
        local, suffix = run_block(model, conditioning, rows, ids, lengths, peers, rollout_keys)
        for now, dest in [(local, estimates), (suffix, final)]:
            for tag, v in now.items():
                dest.setdefault(tag, []).extend(v)
    mean, std = soke_stats()
    matched = [matched_reference(p, r) for p, r in zip(final["true"], ref, strict=True)]
    result = {"split": "val", "dataset": cfg["data"]["name"], "clips": len(rows),
              "temperature": args.temperature, "seed": args.seed, "times": TIMES[:-1],
              "ids": [r["name"] for r in rows], "base_lengths": lengths.tolist(),
              "caption_overlap": overlap,
              "peer_ids": {k: [rows[i]["name"] for i in ids] for k, ids in peers.items()},
              "columns": METRICS, "endpoint_swap": {}, "rollout_swap": {}}
    if args.lexical:
        result["lexical"] = {"n_disjoint_pairs": len(pairs), "eligible_edges": candidates}
    for step in range(5):
        own = estimates["true", step]
        result["endpoint_swap"][str(step)] = {
            k: comparison(estimates[k, step], own, matched, bootstrap_rows, mean, std)
            for k in FIELDS
        }
        for k in ("close", "null"):
            tag = f"{k}_{step}"
            result["rollout_swap"][tag] = comparison(final[tag], final["true"], matched,
                                                    bootstrap_rows, mean, std)
    out = args.output
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, poses in final.items():
        path = out / key
        path.mkdir(exist_ok=True)
        np.savez_compressed(path / "generation.npz",
                            **dict(zip(result["ids"], poses, strict=True)))
    print(json.dumps({"endpoint_near_swap": [
        result["endpoint_swap"][str(i)]["close"]["mean"][:3] for i in range(5)],
        "rollout_near_swap": [result["rollout_swap"][f"close_{i}"]["mean"][:3]
                              for i in range(5)]}), flush=True)


if __name__ == "__main__":
    main()
