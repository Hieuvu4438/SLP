"""External lexical boundaries (FAST) for the exact v2 S/B rows (protocol 07 §8.4).

FAST is an optional external segmentor, not part of this repository and not motion-only.  This
module only *consumes* its output, so C0-C3 can run with lexical boundaries instead of the v2
motion-event heuristic, with everything else unchanged (v2 weights, 5% R, S/S0 and B/B0 same
geometry, same eligible clips).

Boundary file (JSON)::

    {"provenance": {"segmentor": "FAST", "version": "<commit or release>",
                    "alignment": "<video/WiLoR/SMPL-X alignment audit>",
                    "training_data": "<datasets the segmentor was trained on>"},
     "clips": {"phoenix/<name>": {"source_frames": [12, 31, ...], "confidence": [...]}}}

``source_frames`` are boundary positions in the clip's native source frame index (the same
index space as ``item["indices"]``).  Boundaries are converted to crop-local patch events with
the v2 legality rule (3 <= k <= K-3, at least 3 patches apart, strongest first), so the S/B
templates are identical to v2 apart from where the events come from.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..v2_controlled_native25.audit import metadata_window, motion_tracks
from ..v2_controlled_native25.audit import observed_patches as _observed
from ..v2_controlled_native25.data import cohort
from ..v2_controlled_native25.masks import FAMILIES, length_bin, rng_for, sample, segment_template, summarize

REQUIRED_PROVENANCE = ("segmentor", "version", "alignment", "training_data")
EVENT_FAMILIES = {"S", "B", "S0", "B0"}


def load(path):
    """Read and validate a boundary file; returns provenance, per-clip arrays and its hash."""
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    provenance = data.get("provenance") or {}
    missing = [k for k in REQUIRED_PROVENANCE if not provenance.get(k)]
    if missing:
        raise ValueError(f"Boundary provenance is missing {missing}")
    clips = {}
    for key, row in data["clips"].items():
        frames = np.asarray(row["source_frames"], dtype=np.int64)
        if frames.ndim != 1 or (frames < 0).any() or (np.diff(frames) <= 0).any():
            raise ValueError(f"Boundaries of {key} must be increasing non-negative frames")
        confidence = row.get("confidence")
        if confidence is not None:
            confidence = np.asarray(confidence, dtype=float)
            if confidence.shape != frames.shape or not np.isfinite(confidence).all():
                raise ValueError(f"Confidence of {key} must match its boundaries")
        clips[key] = (frames, confidence)
    return {"provenance": provenance, "clips": clips,
            "sha256": hashlib.sha256(raw).hexdigest(), "path": str(path)}


def crop_events(frames, confidence, item, patch, k):
    """Boundaries strictly inside the crop -> crop-local patch events (v2 legality rule)."""
    indices = np.asarray(item["indices"])
    if frames is None or not len(frames) or len(indices) < 2:
        return ()
    inside = (frames > indices[0]) & (frames < indices[-1])
    # The first crop frame at or after the boundary starts the next lexical segment.
    patches = np.searchsorted(indices, frames[inside]) // patch
    order = (np.argsort(-confidence[inside], kind="stable") if confidence is not None
             else np.arange(len(patches)))
    events = []
    for p in patches[order]:
        p = int(p)
        if 3 <= p <= k - 3 and all(abs(p - e) >= 3 for e in events):
            events.append(p)
    return tuple(sorted(events))


def events_for(boundaries, item, patch, k):
    frames, confidence = boundaries["clips"].get(item["v2_key"], (None, None))
    return crop_events(frames, confidence, item, patch, k)


def coverage(boundaries, splits):
    """Per-split/corpus coverage and density; keys outside the given splits are counted."""
    known, out = set(), {}
    for split, clips in splits.items():
        rows = defaultdict(lambda: {"clips": 0, "covered": 0, "boundaries": 0, "seconds": 0.})
        for c in clips:
            known.add(c.key)
            r = rows[c.item["src"]]
            r["clips"] += 1
            frames, _ = boundaries["clips"].get(c.key, (None, None))
            if frames is not None:
                r["covered"] += 1
                r["boundaries"] += len(frames)
            r["seconds"] += len(c.indices) / float(c.source_fps)
        out[split] = {src: r | {"coverage": r["covered"] / max(1, r["clips"]),
                                "boundaries_per_second": r["boundaries"] / max(r["seconds"], 1e-9)}
                      for src, r in rows.items()}
    return {"splits": out, "keys_outside_splits": len(set(boundaries["clips"]) - known),
            "provenance": boundaries["provenance"], "sha256": boundaries["sha256"],
            "train_overlap_of_segmentor": "unverified unless provenance.training_data says so"}


@torch.no_grad()
def calibrate(trainer, source, train, count, draws, boundaries):
    """v2 ``calibrate`` with FAST events in place of motion events (same banks and records)."""
    if any(c.split != "train" for c in train):
        raise ValueError("Mask calibration requires training clips")
    sampled = cohort(train, count, trainer.seed, "mask-audit")
    patch = trainer.hp["patch"]
    tracks = {}
    banks = {f: defaultdict(list) for f in ("S", "B", "R")}
    examples = []
    for c in sampled:
        x, a, _ = source.sample(c, "audit")
        tracks[c.key] = motion_tracks(trainer, x, a)
    for c in sampled:
        for draw in range(draws):
            key = (trainer.seed, "audit", c.key, draw)
            rng = rng_for(*key)
            crop = int(rng.choice(source.crops))
            offset = int(rng.integers(1 + max(0, len(c.indices) - crop)))
            _, a, item = source.sample(c, draw, crop=crop, offset=offset)
            _, energy, _ = metadata_window(tracks[c.key], item, patch, None)
            observed = _observed(a, patch)
            k = len(observed)
            events = events_for(boundaries, item, patch, k)
            for f in ("S", "B"):
                row = segment_template(f, k, events, rng_for(*key, f), c.nominal_fps, patch)
                if row is not None:
                    banks[f][str(length_bin(k))].append(list(row[1:]))
            examples.append((c, key, observed, events, energy, offset))
    c0_structured = {"H": 30 / .95, "C": 25 / .95, "S": 25 / .95, "B": 15 / .95}
    for c, key, observed, events, energy, offset in examples:
        k = len(observed)
        m = sample(observed, c0_structured, key=key, fps=c.nominal_fps, patch=patch,
                   events=events, energy=energy, bank=banks)
        row = m.record(observed, c.nominal_fps, patch, offset)
        banks["R"][str(length_bin(k))].append([row["ratio"], *row["part_counts"]])
    records = []
    for c, key, observed, events, energy, offset in examples:
        for family in FAMILIES:
            m = sample(observed, {family: 100}, key=key, fps=c.nominal_fps, patch=patch,
                       events=events, energy=energy, bank=banks, part_matched=(family == "R"))
            records.append(m.record(observed, c.nominal_fps, patch, offset) |
                           {"id": c.key, "native_event_count": len(events)})
    return {"thresholds": {}, "banks": banks, "summary": summarize(records), "records": records,
            "train_ids": [c.key for c in sampled], "segmentation": "external_lexical_boundaries",
            "boundary_provenance": boundaries["provenance"],
            "boundary_sha256": boundaries["sha256"],
            "linguistic_alignment_verified": False,
            "random_severity_source": "C0 structured draws conditional on non-R",
            "random_audit_part_matched": True}
