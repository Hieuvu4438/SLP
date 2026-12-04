"""Measure lexical contrasts in signer-balanced, arm-matched ASL Citizen quartets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, interval, sample

PALM = [0, 5, 9, 13, 17]
FINGER_TIPS = [4, 8, 12, 16, 20]
LANDMARK_PAIRS = [(i, j) for i, j in combinations(range(21), 2) if
                  i in PALM or j in PALM or i in FINGER_TIPS or j in FINGER_TIPS]
LANDMARK_A, LANDMARK_B = map(np.asarray, zip(*LANDMARK_PAIRS, strict=True))


@dataclass
class Clip:
    name: str
    body: np.ndarray
    hand: np.ndarray
    audit: np.ndarray
    quality: np.ndarray
    side: int
    frames: int


def rows(path: Path, encoding: str = "utf-8") -> list[dict]:
    with path.open(encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle))


def lexical_edges(shortlist: Path, lexicon: Path) -> list[tuple[str, str]]:
    source = rows(lexicon, "latin-1")
    counts = Counter(r["Code"] for r in source)
    codes = {r["EntryID"]: r["Code"] for r in source if r["Code"] and counts[r["Code"]] == 1}
    return sorted({tuple(sorted((codes[r["entry_a"]], codes[r["entry_b"]])))
                   for r in rows(shortlist) if r["entry_a"] in codes and r["entry_b"] in codes})


def normalized_distances(hand: np.ndarray) -> np.ndarray:
    """Similarity-invariant 2D finger distances, scaled by palm length per frame."""
    palm = np.linalg.norm(hand[:, PALM[1:]] - hand[:, :1], axis=-1).mean(axis=1)
    distance = np.linalg.norm(hand[:, LANDMARK_A] - hand[:, LANDMARK_B], axis=-1)
    return distance / np.maximum(palm[:, None], 1.)


def choose_hand(body: np.ndarray) -> int | None:
    # Rows are the left and right wrist. Signal excludes hand joints and confidence.
    excursion = np.linalg.norm(body[:, [4, 5]] - np.median(body[:, [4, 5]], axis=0),
                              axis=-1)
    size = np.quantile(excursion, 0.9, axis=0)
    side = int(size[1] > size[0])
    return side if size[side] >= 0.08 and size[side] >= 1.25 * size[1 - side] else None


def cache_clip(path: Path, video: Path) -> Clip | None:
    with path.open("rb") as handle:
        raw = pickle.load(handle)
    count = len(raw["keypoints"])
    seen = []
    for f, pts, scores in zip(range(count), raw["keypoints"], raw["scores"], strict=True):
        pts, scores = np.asarray(pts), np.asarray(scores)
        if pts.shape == (1, 133, 2) and scores.shape == (1, 133):
            xy, q = pts[0], scores[0]
            if np.isfinite(xy).all() and np.isfinite(q).all():
                seen.append((f, xy, q))
    if len(seen) < max(12, 0.75 * count):
        return None
    idx, xy, scores = zip(*seen, strict=True)
    xy, scores = np.asarray(xy), np.asarray(scores)
    capture = cv2.VideoCapture(str(video))
    frame_size = np.array([capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                           capture.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    capture.release()
    if frame_size.min() <= 0:
        return None
    xy = xy * frame_size
    arms = xy[:, 5:11].astype(np.float64)
    width = np.linalg.norm(arms[:, 1] - arms[:, 0], axis=-1)
    shoulders = arms[:, :2].mean(axis=1)
    valid_body = (scores[:, 5:11].min(axis=1) >= 2.0) & (width >= 10)
    if valid_body.mean() < .85:
        return None
    rel = (arms - shoulders[:, None]) / np.maximum(width[:, None, None], 1)
    side = choose_hand(rel[valid_body])
    if side is None:
        return None
    hb = slice(91 + 21 * side, 112 + 21 * side)
    hands = xy[:, hb].astype(np.float64)
    score = scores[:, hb].mean(axis=1)
    palm = np.linalg.norm(hands[:, 9] - hands[:, 0], axis=-1)
    good = valid_body & (score >= 1.8) & (palm >= 5.)
    if good.mean() < .70 or good.sum() < 12:
        return None

    phase = np.linspace(np.asarray(idx)[good][0], np.asarray(idx)[good][-1], FRAMES)
    native = np.interp(phase, np.asarray(idx)[good], np.arange(good.sum()))
    if np.diff(np.asarray(idx)[good]).max() > max(4, count // 10):
        return None
    rel = rel[good]
    # Order the active arm first and mirror left-dominant clips in the image.
    arm_select = [side + 2, side + 4]
    if side == 0:
        rel[..., 0] *= -1
    arm = sample(rel[:, arm_select].reshape(len(rel), -1), native)
    audit = sample(rel[:, [3 - side, 5 - side]].reshape(len(rel), -1), native)
    dist = sample(normalized_distances(hands[good]), native)
    quality = np.array([good.mean(), np.median(score[good]), np.median(palm[good] / width[good])])
    return Clip(path.stem, arm, dist, audit, quality, side, count)


def load_clips(root: Path, split: str, requested: set[str]) -> tuple[dict, dict]:
    found: dict[str, dict[str, Clip]] = defaultdict(dict)
    counts = Counter()
    for row in rows(root / "splits" / f"{split}.csv"):
        code, person = row["ASL-LEX Code"], row["Participant ID"]
        if code not in requested:
            continue
        p = root / "keypoints" / Path(row["Video file"]).with_suffix(".pkl")
        counts["matching_rows"] += 1
        if not p.is_file():
            counts["missing_cache"] += 1
            continue
        clip = cache_clip(p, root / "videos" / row["Video file"])
        if clip is None:
            counts["failed_quality_or_dominance"] += 1
            continue
        counts["eligible_clips"] += 1
        old = found[code].get(person)
        if old is None or clip.quality[0] > old.quality[0]:
            found[code][person] = clip
    return found, dict(counts)


def ms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def gallery_score(data: dict, first: str, second: str, clip: Clip, part: str) -> float:
    # This alternate arm rule never participates in quartet matching.
    q = getattr(clip, part)
    p, n = [min(ms(q, getattr(c, part)) for c in data[code].values()) for code in (first, second)]
    return float(n - p)


def quartet_metrics(a: Clip, b: Clip, c: Clip, d: Clip) -> tuple[float, ...]:
    ap, fp, anti, direction, quality = [], [], [], [], []
    for x, y in ((a, c), (b, d), (a, d), (b, c)):
        warp = fit_clock(x.body, y.body)
        warped = sample(y.body, warp)
        ap.append(ms(x.body, warped))
        fp.append(ms(x.hand, sample(y.hand, warp)))
        anti.append(ms(x.audit, sample(y.audit, warp)))
        direction.append(ms(np.diff(x.body, axis=0), np.diff(warped, axis=0)))
        quality.append(ms(x.quality, y.quality) + np.log(x.frames / y.frames) ** 2)
    return tuple(gap(v) for v in (ap, fp, anti, direction, quality)) + (np.sqrt(np.mean(ap)),)


def gap(values: list[float]) -> float:
    return (values[2] + values[3] - values[0] - values[1]) / max(sum(values), 1e-12)


def disjoint(edges: list, seed: int) -> list:
    chosen, used = [], set()
    for i in np.random.default_rng(seed).permutation(len(edges)):
        a, b, *_ = edges[i]
        if a in used or b in used:
            continue
        chosen.append(edges[i])
        used.update((a, b))
    return chosen


def report(blocks: list) -> dict:
    if not blocks:
        return {"pairs": 0}
    metrics = np.asarray([r[3] for r in blocks])
    signs = (metrics[:, :7] > 0).astype(float) + 0.5 * (metrics[:, :7] == 0)
    point = np.concatenate((signs, metrics[:, [0, 1, 7]]), axis=1)
    d = np.random.default_rng(842).integers(len(point), size=(5000, len(point)))
    return {"pairs": len(blocks), "columns": ["arm_match", "finger_shape", "inactive_arm",
            "arm_velocity", "coverage_and_duration", "train_gallery_arm",
            "train_gallery_hand", "arm_margin", "finger_margin", "arm_rms_shoulder_units"],
            "estimate": interval(point, d),
            "participant_pair_totals": dict(Counter("|".join(r[2]) for r in blocks))}


def run(root: Path, edges: list) -> tuple[dict, list]:
    codes = {code for pair in edges for code in pair}
    train, counts_train = load_clips(root, "train", codes)
    val, counts_val = load_clips(root, "val", codes)
    signers_train = {s for d in train.values() for s in d}
    signers_val = {s for d in val.values() for s in d}
    if signers_train & signers_val:
        raise ValueError("ASL Citizen gallery and validation signers overlap")
    tiers = (.04, .08, .15)
    selected = {t: [] for t in tiers}
    total_quartets, total_edges = 0, 0
    for x, y in edges:
        if not train.get(x) or not train.get(y):
            continue
        participants = sorted(set(val.get(x, {})) & set(val.get(y, {})))
        total_edges += len(participants) >= 2
        trials = []
        for p, q in combinations(participants, 2):
            a, b, c, d = val[x][p], val[y][p], val[x][q], val[y][q]
            if a.side != b.side or c.side != d.side:
                continue
            total_quartets += 1
            margins = quartet_metrics(a, b, c, d)
            if margins[-1] > .35:
                continue
            trials.append((abs(margins[0]), (p, q), margins, (a, b, c, d)))
        if not trials:
            continue
        jitter, pair, margin, clips = min(trials, key=lambda u: (u[0], u[1]))
        gallery = [np.mean([gallery_score(train, x, y, clips[0], part),
                            gallery_score(train, y, x, clips[1], part),
                            gallery_score(train, x, y, clips[2], part),
                            gallery_score(train, y, x, clips[3], part)])
                   for part in ("body", "hand")]
        for threshold in tiers:
            if jitter <= threshold:
                value = (*margin[:5], *gallery, margin[-1])
                selected[threshold].append((x, y, pair, value, tuple(c.name for c in clips)))
    strict = disjoint(selected[.08], 715)
    return {
        "source": "ASL Citizen official train/val; local single-view COCO WholeBody 2D",
        "split_sha256": {p: hashlib.sha256((root / "splits" / f"{p}.csv").read_bytes()).hexdigest()
                         for p in ("train", "val")},
        "input_edges": len(edges), "edges_with_two_val_signers": total_edges,
        "quiz_quartets": total_quartets, "train_signers": len(signers_train),
        "validation_signers": len(signers_val), "caliper_0.08": report(strict),
        "gallery": counts_train, "validation": counts_val,
        "sensitivity": {str(t): report(disjoint(blocks, 715)) for t, blocks in selected.items()},
        "all_eligible_by_caliper": {str(t): len(v) for t, v in selected.items()},
    }, strict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asl-citizen", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = lexical_edges(args.shortlist, args.lexicon)
    result, quartets = run(args.asl_citizen, manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "quartets.json").write_text(json.dumps(quartets, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
