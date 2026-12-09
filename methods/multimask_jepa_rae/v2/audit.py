"""Train-only mask calibration plus fixed-clip policy simulation."""

from collections import defaultdict

import numpy as np
import torch

from ..masks import WRISTS
from .data import cohort
from .masks import (FAMILIES, length_bin, motion_metadata, rng_for, sample, segment_template,
                    summarize)


@torch.no_grad()
def motion_tracks(trainer, x, a):
    """Angular displacements and torso-relative wrists with invalid pairs excluded."""
    x, a = x.to(trainer.device), a.to(trainer.device)
    geometry = trainer.geometry
    rot = geometry.matrices(x)
    rot = torch.where(a[..., None, None], rot, torch.eye(3, device=x.device))
    rel = rot[:-1, 10:].transpose(-1, -2) @ rot[1:, 10:]
    v = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    angles = ((v - 1) / 2).clamp(-1, 1).acos()
    angles = angles.masked_fill(~(a[1:, 10:] & a[:-1, 10:]), float("nan"))
    wrist = geometry.wrist_tracks(rot)
    observed = geometry.joint_confidence(a.float())[..., WRISTS].bool()
    speed = torch.diff(wrist, dim=0).norm(dim=-1)
    speed = speed.masked_fill(~(observed[1:] & observed[:-1]), float("nan"))
    return angles.cpu().numpy(), speed.cpu().numpy()


def observed_patches(a, patch):
    return np.logical_or.reduceat(a.numpy(), np.arange(0, len(a), patch), axis=0)


def metadata_window(tracks, item, patch, threshold):
    first = item["crop_offset"]
    indices = item["indices"]
    tracks = [t[first:first + len(indices) - 1] for t in tracks]
    return motion_metadata(*tracks, indices, item["source_fps"], patch, threshold)


def calibrate(trainer, source, train, count, draws):
    """Calibrate event threshold/template banks and R severity from train IDs only."""
    if any(c.split != "train" for c in train):
        raise ValueError("Mask calibration requires training clips")
    sampled = cohort(train, count, trainer.seed, "mask-audit")
    patch = trainer.hp["patch"]
    tracks = {}
    energies = defaultdict(list)
    for c in sampled:
        x, a, item = source.sample(c, "audit")
        tracks[c.key] = motion_tracks(trainer, x, a)
        _, _, energy = metadata_window(tracks[c.key], item, patch, None)
        if len(energy):
            energies[c.item["src"]].extend(energy.tolist())
    thresholds = {name: float(np.quantile(values, .35)) for name, values in energies.items()}
    banks = {f: defaultdict(list) for f in ("S", "B", "R")}
    examples = []
    for c in sampled:
        for draw in range(draws):
            key = (trainer.seed, "audit", c.key, draw)
            rng = rng_for(*key)
            crop = int(rng.choice(source.crops))
            offset = int(rng.integers(1 + max(0, len(c.indices) - crop)))
            _, a, item = source.sample(c, draw, crop=crop, offset=offset)
            events, energy, _ = metadata_window(tracks[c.key], item, patch,
                                                thresholds.get(c.item["src"]))
            observed = observed_patches(a, patch)
            k = len(observed)
            for f in ("S", "B"):
                row = segment_template(f, k, events, rng_for(*key, f),
                                       c.nominal_fps, patch)
                if row is not None:
                    banks[f][str(length_bin(k))].append(list(row[1:]))
            examples.append((c, key, observed, events, energy, offset))
    # R gets the real discrete severity with calibration-only R bootstrapped at 10%.
    # Use the conditional structured distribution, avoiding a self-referential histogram.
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
    return {"thresholds": thresholds, "banks": banks,
            "summary": summarize(records), "records": records,
            "train_ids": [c.key for c in sampled],
            "segmentation": "motion_event_heuristic", "linguistic_alignment_verified": False,
            "random_severity_source": "C0 structured draws conditional on non-R",
            "random_audit_part_matched": True}
