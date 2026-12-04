"""Measure the physical information in a cross-signer exemplar before training a flow."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from configs.experiments.morae_slp.audit_signspark_csl_timing import DataOnly
from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, geometry, joint_data
from configs.experiments.morae_slp.probe_rwth_window_readout import aligned_clips
from configs.experiments.morae_slp.probe_shared_clock import sample
from configs.experiments.morae_slp.probe_wrist_hand_factorial import (
    ALIGNMENT,
    FINGERS,
    WRIST,
    global_wrist,
    transplanted_wrists,
)
from methods.morae_slp.retrieval import normalise
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, madis_crop
from slp.evaluation.metrics import pairwise_part_cost
from slp.evaluation.smplx_fk import default_fk, soke_stats

GRID = 12
ARMS = ("base", "same_retarget", "wrong_retarget", "same_local", "same_reverse",
        "same_orientation", "same_fingers", "target_oracle")


class Occurrence(NamedTuple):
    stem: str
    signer: str
    caption: str
    transcript: str
    neighbors: tuple[str, str]
    word: str
    length: int
    motion: np.ndarray


class Patch(NamedTuple):
    begin: int
    end: int
    goal: np.ndarray
    positive: Occurrence
    negative: Occurrence
    details: dict


def csl_clips(cfg, split, annotations):
    data = load_sign_smplx_split(cfg, split)
    data.targets.crop = False
    root = Path(cfg["data"]["root"])
    with gzip.open(root / f"csl_clean.{split}", "rb") as handle:
        metadata = {r["name"]: r for r in pickle.load(handle)}
    with annotations.open("rb") as handle:
        external = DataOnly(handle).load()
    groups = defaultdict(list)
    for row in external:
        groups[row["video_file"]].append((row["label"], row["start"], row["end"]))
    for i, row in enumerate(data.inputs):
        spans = sorted(groups[row["name"]], key=lambda x: (x[1], x[2]))
        if [s[0] for s in spans] != row["gloss"].split() or not spans:
            continue
        pose = data.targets[i]
        meta = metadata[row["name"]]
        if len(pose) != meta["num_frames"]:
            continue
        if any(a[2] > b[1] for a, b in zip(spans, spans[1:], strict=False)):
            continue
        if not all(0 <= lo < hi <= len(pose) for _, lo, hi in spans):
            continue
        yield row, str(meta["signer"]), spans, np.arange(len(pose)), pose


def corpus_clips(args, cfg, split):
    if args.data == "phoenix":
        return aligned_clips(args.archive, cfg, split, args.raw_root)
    return csl_clips(cfg, split, args.train_spans if split == "train" else args.dev_spans)


def span_indices(frames, span):
    return np.flatnonzero((frames >= span[1]) & (frames < span[2]))


def windows(spans, frames):
    words = [s[0] for s in spans]
    for j in range(1, len(spans) - 1):
        ix = span_indices(frames, spans[j])
        if len(np.unique(frames[ix])) < 3:
            continue
        yield j, words[j], (words[j - 1], words[j + 1]), ix


def collect(args, cfg):
    by_word, by_neighbor = defaultdict(list), defaultdict(list)
    for row, signer, spans, frames, pose in corpus_clips(args, cfg, "train"):
        caption = normalise(row["text"])
        for _, word, near, ix in windows(spans, frames):
            motion = sample(pose, np.linspace(ix[0], ix[-1], GRID)).astype(np.float32)
            entry = Occurrence(row["name"], signer, caption, row["gloss"], near, word,
                               len(ix), motion)
            by_word[word].append(entry)
            for side, neighbor in enumerate(near):
                by_neighbor[side, neighbor].append(entry)
    return by_word, by_neighbor


def choose(word, near, q, length, signer, row, library):
    by_word, by_neighbor = library
    canonical = normalise(row["text"])
    factual = set(row["gloss"].split())

    def accepts(x):
        return (x.signer != signer and x.caption != canonical and x.transcript != row["gloss"]
                and .55 * length <= x.length <= 1.8 * length)

    correct = [x for x in by_word[word] if accepts(x)]
    if not correct:
        return None
    allowed = {x.signer for x in correct}
    other = [x for side, g in enumerate(near) for x in by_neighbor[side, g]
             if x.signer in allowed and x.word not in factual and accepts(x)]
    if not other:
        return None

    def best_by_signer_and_context(pool):
        motion = np.stack([x.motion[:, ALIGNMENT] for x in pool])
        rmse = np.square(motion - q[None, :, ALIGNMENT]).mean((1, 2))
        duration = np.abs(np.log(np.array([x.length for x in pool]) / length))
        context = np.array([sum(a != b for a, b in zip(x.neighbors, near, strict=True))
                            for x in pool])
        cost = rmse + .5 * duration + .25 * context
        best = {}
        for i in np.argsort(cost, kind="stable"):
            best.setdefault((pool[i].signer, int(context[i])), (float(cost[i]), pool[i]))
        return best

    a = best_by_signer_and_context(correct)
    b = best_by_signer_and_context(other)
    common = a.keys() & b.keys()
    if not common:
        return None
    key = min(common, key=lambda k: (sum((a[k][0], b[k][0])) + abs(a[k][0] - b[k][0]), k))
    return a[key][1], b[key][1], (a[key][0], b[key][0]), 2 - key[1]


def updates(base, source, retarget, side):
    x = base[:, side].reshape(-1, 3)
    if retarget and side == WRIST:
        y = transplanted_wrists(base, source).reshape(-1, 3)
    else:
        y = source[:, side].reshape(-1, 3)
    rot = Rotation.from_rotvec(x)
    relative = (rot.inv() * Rotation.from_rotvec(y)).as_rotvec().reshape(len(base), -1, 3)
    return rot, relative


def perturb(base, good, bad, truth, standard, strength):
    mean, std, offset = standard
    physical = base * std + mean + offset
    raw = [(p * std + mean + offset) for p in (good, bad, good, good[::-1].copy(), truth)]
    taper = np.power(np.sin(np.pi * (np.arange(len(base)) + .5) / len(base)), 2)
    out = {k: base.copy() for k in ARMS}
    sizes = []
    for sl in (WRIST, FINGERS):
        operations = [updates(physical, x, retarget, sl)
                      for x, retarget in zip(raw, (True, True, False, True, True), strict=True)]
        magnitudes = [np.sqrt(np.mean((d * taper[:, None, None]) ** 2)) for _, d in operations]
        # All donor controls move by the same RMS angular distance for each articulator.
        common = strength * min(magnitudes[:4])
        sizes.append(common)
        names = ("same_retarget", "wrong_retarget", "same_local", "same_reverse", "target_oracle")
        for j, name in enumerate(names):
            rot, delta = operations[j]
            gain = (min(common / max(magnitudes[j], 1e-8), 1.) if j < 4 else strength)
            angle = (delta * (gain * taper)[:, None, None]).reshape(-1, 3)
            moved = (rot * Rotation.from_rotvec(angle)).as_rotvec().reshape(len(base), -1)
            corrected = (moved - mean[sl] - offset[sl]) / std[sl]
            out[name][:, sl] = corrected
            if j == 0:
                out["same_orientation" if sl == WRIST else "same_fingers"][:, sl] = corrected
    return out, sizes


def angular_errors(x, y, standard):
    mean, std, offset = standard
    a, b = (z * std + mean + offset for z in (x, y))
    palms = [(global_wrist(a, side)[1].inv() * global_wrist(b, side)[1]).magnitude()
             for side in (0, 1)]
    fingers = (Rotation.from_rotvec(a[:, FINGERS].reshape(-1, 3)).inv()
               * Rotation.from_rotvec(b[:, FINGERS].reshape(-1, 3))).magnitude()
    return np.rad2deg(np.mean(palms)), np.rad2deg(fingers.mean())


def matching_clips(args, cfg, library):
    with np.load(args.generation, allow_pickle=False) as f:
        bank = dict(f)
    found = []
    for row, signer, spans, native, pose in corpus_clips(args, cfg, "val"):
        name = row["name"]
        base = bank.get(name, bank.get(name.replace("/", "__")))
        if base is None:
            continue
        p, frames = madis_crop(pose), madis_crop(native)
        regions = []
        end = -1
        for ordinal, word, near, ix in windows(spans, frames):
            shift = np.linspace(ix[0], ix[-1], GRID) / (len(p) - 1)
            q = sample(base, shift * (len(base) - 1))
            a, b = np.rint(shift[[0, -1]] * (len(base) - 1)).astype(int)
            if b - a < 3 or a <= end:
                continue
            match = choose(word, near, q, len(ix), signer, row, library)
            if match is None:
                continue
            y = sample(p, np.linspace(ix[0], ix[-1], b - a + 1))
            good, bad, costs, neighbor_matches = match
            details = {"clip": name, "occurrence": ordinal, "gloss": word, "neighbors": near,
                       "receiver_signer": signer, "distractor": bad.word,
                       "donor_signer": good.signer, "positive_id": good.stem,
                       "negative_id": bad.stem, "neighbor_matches": neighbor_matches,
                       "matching_cost": list(costs), "positive_exact_context": near == good.neighbors,
                       "negative_exact_context": near == bad.neighbors}
            regions.append(Patch(a, b + 1, y, good, bad, details))
            end = b
        if regions:
            found.append((row, base, p, regions))
    if args.clips and len(found) > args.clips:
        selected = sorted(np.random.default_rng(7324).choice(len(found), args.clips, replace=False))
        found = [found[i] for i in selected]
    return found


def standard_pose():
    offset = np.zeros(133, dtype=np.float32)
    rig = default_fk().layer
    offset[30:75] = rig.left_hand_mean.cpu().numpy()
    offset[75:120] = rig.right_hand_mean.cpu().numpy()
    return (*soke_stats(), offset)


def patch_rows(args, cfg, library):
    std = standard_pose()
    items, produced, refs, local = [], defaultdict(list), [], defaultdict(list)
    pairs = []
    for row, base, p, regions in matching_clips(args, cfg, library):
        replacements = {k: base.copy() for k in ARMS}
        clip_scores = defaultdict(list)
        for a, b, y, good, bad, details in regions:
            pos, neg = (sample(x.motion, np.linspace(0, GRID - 1, len(y))) for x in (good, bad))
            effects, sizes = perturb(base[a:b], pos, neg, y, std, args.strength)
            for arm, out in effects.items():
                replacements[arm][a:b] = out
                clip_scores[arm].append((*angular_errors(out, y, std), out, y))
            pairs.append(details | {"tapered_update_radians": sizes})
        items.append(row)
        refs.append(p)
        for arm, arr in replacements.items():
            produced[arm].append(arr)
            local[arm].append(clip_scores[arm])
    return items, refs, produced, local, pairs


def local_scores(rows):
    # FK uses the same rig/statistics as the full-clip SOKE path.
    wanted = [z for clip in rows for r in clip for z in r[2:]]
    lengths = [len(x) for x in wanted]
    packed = default_fk()(np.concatenate(wanted), chunk=256)
    points = list(zip(*(torch.split(t.cpu(), lengths) for t in packed), strict=True))
    out, offset = [], 0
    for clip in rows:
        span_stats = []
        for palm, fingers, _, _ in clip:
            a, b = points[offset][1:], points[offset + 1][1:]
            offset += 2
            jpe = np.mean([np.diag(pairwise_part_cost(u, v)).mean() for u, v in zip(a, b)])
            pa = np.mean([np.diag(pairwise_part_cost(u, v, align="procrustes")).mean()
                          for u, v in zip(a, b)])
            va, vb = [torch.cat([x - x[:, :1] for x in p], dim=1).diff(dim=0)
                      for p in (a, b)]
            velocity = float((va - vb).norm(dim=-1).mean())
            span_stats.append([palm, fingers, jpe * 100, pa * 100, velocity * 100])
        out.append(np.mean(span_stats, axis=0))
    return np.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("phoenix", "csl"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--dev-spans", type=Path)
    p.add_argument("--strength", type=float, default=.70)
    p.add_argument("--clips", type=int, default=96)
    args = p.parse_args()
    if args.data == "phoenix" and args.archive is None:
        p.error("--archive is required for Phoenix")
    if args.data == "csl" and (args.train_spans is None or args.dev_spans is None):
        p.error("--train-spans and --dev-spans are required for CSL")
    if not 0 < args.strength <= 1.:
        p.error("--strength must be between 0 and 1")
    torch.set_num_threads(1)
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    library = collect(args, cfg)
    print("Train occurrences", sum(map(len, library[0].values())), flush=True)
    rows, truth, outputs, local, pairs = patch_rows(args, cfg, library)
    if not rows:
        raise ValueError("No matched positive/negative cross-signer donor pairs")
    print("Dev clips", len(rows), "occurrences", len(pairs), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    ref = joint_data(truth)
    ref_speed = dynamics_of(ref)
    result = {
        "split": "val", "clips": len(rows), "occurrences": len(pairs), "strength": args.strength,
        "local_columns": ["palm_deg", "finger_deg", "hand_jpe_cm", "hand_pa_cm",
                          "hand_velocity_error_cm_per_frame"],
        "arms": {},
    }
    metrics = {}
    for arm, poses in outputs.items():
        fk = joint_data(poses)
        fields = geometry(fk, ref)
        native = np.stack(list(fields.values()), -1)
        value = local_scores(local[arm])
        result["full_columns"] = list(fields)
        axes = np.stack([dynamics_of(fk), ref_speed])
        scores = np.column_stack([value, native])
        entry = {"local": value.mean(0).tolist(), "full": native.mean(0).tolist(),
                 "speed_ratios": (axes[0] / axes[1]).tolist()}
        if arm != "base":
            entry["delta_vs_base"] = paired_intervals(scores - metrics["base"], rows)
        if arm == "wrong_retarget":
            result["same_minus_wrong"] = paired_intervals(metrics["same_retarget"] - scores, rows)
        metrics[arm] = scores
        result["arms"][arm] = entry
        (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
        folder = args.output / arm
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "generation.npz",
                            **{r["name"]: v for r, v in zip(rows, poses, strict=True)})
        print(arm, entry["local"], entry["full"], flush=True)
    (args.output / "donors.json").write_text(json.dumps(pairs, indent=2) + "\n")
    np.savez(args.output / "by_clip.npz", **metrics, ids=[r["name"] for r in rows])


if __name__ == "__main__":
    main()
