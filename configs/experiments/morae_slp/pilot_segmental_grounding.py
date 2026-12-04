"""Fit local evidence on OOF rollouts and align fixed text proposals on dev."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_repeat_masked_signs import linked, split_rows, views
from configs.experiments.morae_slp.prepare_receiver_oof import resample
from methods.morae_slp.receiver_slot_flow import PROXIMAL
from methods.morae_slp.retrieval import normalise
from methods.morae_slp.segmental_grounding import (
    LocalGlossEvidence,
    duration_ratios,
    frame_occurrence,
    gloss_loss,
    segmental_decode,
)
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss

WEIGHTS = (0., .10, .25, .50, 1., 2.)
METRICS = ("lexical_frames", "gloss_at_reference_midpoint", "occurrence_frames",
           "boundary_mae_pct", "kept_candidate_fraction")


def partition(fit_names, train_rows, dev_rows):
    # Keep complete caption and full-transcript groups away from calibration.
    dev_caps = {normalise(x["text"]) for x in dev_rows}
    dev_gloss = {x["gloss"] for x in dev_rows}
    official = {r["name"]: r for r in train_rows}
    groups = defaultdict(list)
    for i, name in enumerate(fit_names):
        row = official[name]
        caption = normalise(row["text"])
        if caption not in dev_caps and row["gloss"] not in dev_gloss:
            groups[caption].append(i)
    # Put transcript aliases that are shared with calibration into neither fit nor calibration.
    cal = [i for cap, group in groups.items() if int.from_bytes(hashlib.sha256(cap.encode()).digest()[:4], "little")
           % 8 == 0 for i in group]
    cal_gloss = {official[fit_names[i]]["gloss"] for i in cal}
    cal_id = set(cal)
    fit = [i for group in groups.values() for i in group
           if i not in cal_id and official[fit_names[i]]["gloss"] not in cal_gloss]
    return np.asarray(sorted(fit)), np.asarray(sorted(cal))


def already_probed(cache):
    if cache is None:
        return set()
    rows = torch.load(cache, weights_only=True, mmap=True)["rows"]
    used = set()
    for fold in (0, 1):
        _, candidates, _ = split_rows(rows, fold)
        used.update(rows[a]["caption"] for a, _ in views(linked(rows, candidates), disjoint=True))
    return used


def articulated_representation(x, rig):
    pair_a, pair_b = torch.triu_indices(6, 6, offset=1, device=x.device)
    wrist, tip = rig.positions(x, shoulder_relative=True)
    points = torch.cat((torch.zeros_like(tip[:, :, :1]), tip), dim=2)
    shape = (points[..., pair_a, :] - points[..., pair_b, :]).norm(dim=-1)
    shape = shape / tip.norm(dim=-1).amax(dim=-1, keepdim=True).clamp_min(1.)
    geo = torch.cat((wrist.flatten(1) / 20, tip.flatten(1) / 10, shape.flatten(1)), dim=1)
    return torch.cat((x[..., PROXIMAL], x[..., 24:30], geo.reshape(*x.shape[:2], -1)), dim=-1)


@torch.inference_mode()
def represent(poses, rig, device, physical):
    out = []
    for src in poses.split(48):
        x = src.to(device=device, dtype=torch.float32)
        features = articulated_representation(x, rig) if physical else x[..., PROXIMAL]
        out.append(features.half())
    return torch.cat(out)


def standardizer(x):
    whole = x.float()
    return whole.mean((0, 1)), whole.std((0, 1)).clamp_min(.05)


def normalize(x, offset):
    center, scale = offset
    return ((x.float() - center) / scale).clamp(-10, 10)


def train_model(source, words, bounds, vocabulary, updates, label):
    device = source.device
    torch.manual_seed(1654)
    model = LocalGlossEvidence(source.shape[-1], vocabulary).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=.025,
                                  fused=device.type == "cuda")
    rng = torch.Generator(device=device).manual_seed(2437)
    moments = standardizer(source)
    for i in range(updates):
        k = torch.randint(len(source), (64,), device=device, generator=rng)
        x = normalize(source[k], moments)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            e = model(x, words[k])
        loss = gloss_loss(e, words[k], bounds[k])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if (i + 1) % 350 == 0 or i + 1 == updates:
            print(label, i + 1, round(loss.item(), 5), flush=True)
    return model.eval(), moments


@torch.inference_mode()
def evidence(model, source, moments, words, supported):
    out = []
    std = words.to(source.device)
    for start in range(0, len(source), 96):
        q = slice(start, start + 96)
        res = model(normalize(source[q], moments), std[q]).float().cpu().numpy()
        out.extend(v[:, row > 0] for v, row in zip(res, words[q].numpy(), strict=True))
    # Use a neutral score for candidates with sparse training support.
    for v, row in zip(out, words.numpy(), strict=True):
        v[:, ~supported[row[row > 0]]] = 0.
    return out


def sequence_rows(x):
    return [r[r > 0] for r in x.numpy()]


def perturb_plans(gold, vocabulary):
    rng = np.random.default_rng(1227)
    proposals = []
    for row in gold:
        edit = rng.integers(4)
        ix = rng.integers(len(row))
        if edit == 0 and len(row) > 2:
            proposal = np.delete(row, ix)
        elif edit == 1:
            proposal = np.insert(row, ix, rng.choice(vocabulary))
        elif edit == 2:
            proposal = row.copy()
            proposal[ix] = rng.choice(vocabulary)
        else:
            proposal = row.copy()
        proposals.append(proposal)
    return proposals


def as_tensor(proposals):
    return torch.nn.utils.rnn.pad_sequence([torch.from_numpy(x) for x in proposals], batch_first=True)


def measure(path, proposed, true, bounds, frames, *, known):
    ticks = path / frames
    goal = frame_occurrence(bounds, frames)
    guessed = frame_occurrence(ticks, frames)
    lexical = ((proposed[guessed] == true[goal]) & (true[goal] > 1)).mean()
    mid = np.searchsorted(ticks[1:-1], (bounds[1:] + bounds[:-1]) * .5, side="right")
    midpoint = ((proposed[mid] == true) & (true > 1)).mean()
    occurrence = (guessed == goal).mean() if known else np.nan
    boundary = 100 * np.abs(ticks[1:-1] - bounds[1:-1]).mean() if known and len(true) > 1 else np.nan
    return np.array([lexical, midpoint, occurrence, boundary, (np.diff(path) > 0).mean()])


def decode(scores, proposals, ratios, weight, drop_cost, *, flat=False):
    result = []
    for s, words in zip(scores, proposals, strict=True):
        r = np.ones(len(words)) if flat else ratios[words]
        result.append(segmental_decode(s, r, motion_weight=weight, drop_cost=drop_cost))
    return result


def grid_calibration(model, moments, features, gold, bounds, ratios, counts):
    proposals = perturb_plans(gold, np.flatnonzero(counts >= 4))
    scores = evidence(model, features, moments, as_tensor(proposals), counts >= 4)
    candidates = []
    for w in WEIGHTS:
        for skip in (None, 1., 2.):
            paths = decode(scores, proposals, ratios, w, skip)
            measured = [measure(p, s, t, b, features.shape[1], known=False)[:2]
                        for p, s, t, b in zip(paths, proposals, gold, bounds, strict=True)]
            criterion = np.mean(measured, axis=0)
            candidates.append({"weight": w, "drop_cost": skip, "metrics": criterion.tolist(),
                               "criterion": float(.5 * criterion.sum())})
    return max(candidates, key=lambda x: x["criterion"]), candidates


def modifications(values):
    return {"ordered": values,
            "time_shuffled": [np.roll(a, len(a) // 3, axis=0) for a in values],
            "time_constant": [np.broadcast_to(a.mean(axis=0), a.shape) for a in values]}


def statistics(a, rows, known):
    cols = np.array([0, 1, 2, 3, 4] if known else [0, 1, 4])
    valid = np.isfinite(a[:, cols]).all(1)
    selected = [r for r, use in zip(rows, valid, strict=True) if use]
    result = paired_intervals(a[valid][:, cols], selected)
    return {METRICS[i]: {"mean": result["mean"][j],
                         "ci95": [result["ci95"][0][j], result["ci95"][1][j]]}
            for j, i in enumerate(cols)}


def track(dst, key, partitions, q, actual, bounds, frames, matched):
    assert len(q) == len(partitions)
    values = [measure(p, w, t, b, frames, known=matched)
              for p, w, t, b in zip(partitions, q, actual, bounds, strict=True)]
    dst[key] = np.stack(values)


def scopes_report(results, rows, fresh, known):
    report = {}
    for scope, mask in (("all", np.ones(len(rows), dtype=bool)), ("fresh", fresh)):
        if scope == "fresh" and (mask.all() or not mask.any()):
            continue
        subset = [r for r, keep in zip(rows, mask, strict=True) if keep]
        report[scope] = {"clips": len(subset), "metrics": {}, "comparisons": {}}
        for label, values in results.items():
            report[scope]["metrics"][label] = statistics(values[mask], subset, known)
            if label == "uniform":
                continue
            base = label.removesuffix("_ordered") + "_prior" if label.endswith("_ordered") else "uniform"
            if base not in results:
                base = "uniform"
            report[scope]["comparisons"][f"{label}_minus_{base}"] = statistics(
                values[mask] - results[base][mask], subset, known)
            if label.endswith("_ordered"):
                for other in ("_time_shuffled", "_time_constant"):
                    k = label.removesuffix("_ordered") + other
                    if k in results:
                        report[scope]["comparisons"][f"{label}_minus_{k}"] = statistics(
                            values[mask] - results[k][mask], subset, known)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--repeat-cache", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=1400)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train")
    dev = load_sign_smplx_split(cfg, "val")
    bank, bundle, atlas = (torch.load(args.cache / f"{n}.pt", weights_only=True, mmap=True)
                           for n in ("fit", "dev", "atlas"))
    n_words = max(atlas["vocab"].values()) + 1
    fit, cal = partition(bank["names"], train.inputs, dev.inputs)
    if not len(fit) or not len(cal):
        raise ValueError("Need fit and calibration captions held apart from dev")
    cal = np.sort(np.random.default_rng(441).choice(cal, min(len(cal), 240), replace=False))
    ratios, counts = duration_ratios(bank["words"][fit].numpy(), bank["bounds"][fit].numpy(), n_words)
    rows = dev.inputs
    v3 = bundle["v3"]
    if v3["predicted"]["names"] != [r["name"] for r in rows]:
        raise ValueError("Unexpected dev manifest")
    ids = v3["known_ids"].numpy()
    observed = [rows[i] for i in ids]
    used = already_probed(args.repeat_cache)
    fresh = np.array([normalise(r["text"]) not in used for r in observed])
    predictions = sequence_rows(v3["predicted"]["words"])
    actual = sequence_rows(v3["known"]["words"])
    bounds = [b[:len(w) + 1] for b, w in zip(v3["bounds"].numpy(), actual, strict=True)]
    cal_gold = sequence_rows(bank["words"][cal])
    cal_bounds = [b[:len(w) + 1] for b, w in zip(bank["bounds"][cal].numpy(), cal_gold, strict=True)]
    truth = torch.from_numpy(np.stack([resample(dev.targets[i]) for i in ids])).half()
    frames = truth.shape[1]
    report = {"data": args.data, "fit": len(fit), "calibration": len(cal), "dev": len(rows),
              "dev_aligned": len(observed), "dev_unseen_from_masked_probe": int(fresh.sum()),
              "updates": args.updates, "calibration_uses_synthetic_edits": True,
              "known_vocabulary_frame_ceiling": float(np.mean([
                  np.isin(w[frame_occurrence(b, frames)], q[(q > 1)]).mean()
                  for w, b, q in zip(actual, bounds, [predictions[i] for i in ids], strict=True)
              ])), "calibrations": {}, "scores": {}}
    print({k: v for k, v in report.items() if k not in {"scores", "calibrations"}}, flush=True)
    scenarios = {"predicted": defaultdict(dict), "known": defaultdict(dict)}
    plans = {"fmt_names": [r["name"] for r in rows], "word_ids": v3["predicted"]["words"]}
    uniform = {k: [np.rint(np.linspace(0, frames, len(q) + 1)).astype(int) for q in words]
               for k, words in (("predicted", predictions), ("known", actual))}
    for source in ("coarse", "v3", "real"):
        track(scenarios["predicted"][source], "uniform", [uniform["predicted"][i] for i in ids],
              [predictions[i] for i in ids], actual, bounds, frames, False)
        track(scenarios["known"][source], "uniform", uniform["known"], actual, actual, bounds, frames, True)
    plans["uniform"] = [torch.from_numpy(x) for x in uniform["predicted"]]
    rig = SigningEndpointLoss(None).to(device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    for arm, physical, fit_input in (("proximal_oof", False, "coarse"), ("hands_oof", True, "coarse"),
                                     ("hands_reference", True, "target")):
        tr = represent(bank[fit_input][fit], rig, device, physical)
        heldout = represent(bank[fit_input][cal], rig, device, physical)
        model, moments = train_model(tr, bank["words"][fit].to(device), bank["bounds"][fit].to(device),
                                     n_words, args.updates, arm)
        del tr
        calibrated, sweep = grid_calibration(model, moments, heldout, cal_gold, cal_bounds, ratios, counts)
        del heldout
        report["calibrations"][arm] = {"selected": calibrated, "grid": sweep}
        print(arm, calibrated, flush=True)
        weights = {"model": model.state_dict(), "offset": moments, "calibration": calibrated}
        torch.save(weights, args.output / f"{arm}.pt")
        base_w = calibrated["weight"]
        skip = calibrated["drop_cost"]
        for source in ("coarse", "v3", "real"):
            if arm == "hands_reference" and source != "real":
                continue
            raw = truth if source == "real" else bundle[source]["source"]
            z = represent(raw, rig, device, physical)
            for mode in ("predicted", "known"):
                if mode == "known":
                    feat, words, q = (z if source == "real" else z[ids]), v3["known"]["words"], actual
                elif source == "real":
                    feat, words = z, v3["predicted"]["words"][ids]
                    q = [predictions[i] for i in ids]
                else:
                    feat, words, q = z, v3["predicted"]["words"], predictions
                v = evidence(model, feat, moments, words, counts >= 4)
                decoded = {key: decode(u, q, ratios, weight, skip if mode == "predicted" else None)
                           for key, (u, weight) in {
                               "prior": (v, 0.), **{k: (e, base_w) for k, e in modifications(v).items()}
                           }.items()}
                full = mode == "predicted" and source != "real"
                if full:
                    for tag in ("prior", "ordered", "time_shuffled", "time_constant"):
                        plans[f"{source}_{arm}_{tag}"] = [torch.from_numpy(x) for x in decoded[tag]]
                for tag, value in decoded.items():
                    track(scenarios[mode][source], f"{arm}_{tag}", [value[i] for i in ids] if full else value,
                          [q[i] for i in ids] if full else q, actual, bounds, frames, mode == "known")
            del z
    torch.save(plans, args.output / "partitions.pt")
    report["scores"] = {mode: {src: scopes_report(vals, observed, fresh, mode == "known")
                               for src, vals in groups.items()} for mode, groups in scenarios.items()}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
