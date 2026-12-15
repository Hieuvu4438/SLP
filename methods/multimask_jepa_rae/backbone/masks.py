"""Complementary masks over artificial visibility on the joint×patch lattice."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .pose import MANUAL, PARTS, WRISTS

FAMILIES = ("ham", "cam", "spm", "tam", "random")
# SMPL-X stores the finger chains index/middle/pinky/ring/thumb for both sides.
ARM = tuple(tuple(MANUAL.index(j) for j in arm) for arm in ((16, 18, 20), (17, 19, 21)))


@dataclass
class Mask:
    visible: torch.Tensor
    family: list[str]
    fallback: list[bool]
    ratios: list[float]
    target_slots: list[int]


@torch.no_grad()
def motion_events(x, available, lengths, geometry, fps):
    """Heuristic motion minima using wrist speeds plus finger angular displacement."""
    from slp import geometry as so3

    rotations = geometry.matrices(x)
    wrist = geometry.wrist_tracks(rotations)
    observed = geometry.joint_confidence(available.float())[..., WRISTS].bool()
    wrist_valid = observed[:, 1:] & observed[:, :-1]
    speed = (wrist[:, 1:] - wrist[:, :-1]).norm(dim=-1).clamp_max(0.3) / 0.1
    speed = (speed * wrist_valid).sum(-1) / wrist_valid.sum(-1).clamp_min(1)
    finger_valid = available[:, 1:, 10:] & available[:, :-1, 10:]
    rel = rotations[:, :-1, 10:].transpose(-1, -2) @ rotations[:, 1:, 10:]
    angles = so3.matrix_to_aa(rel).norm(dim=-1)
    finger = (angles * finger_valid).sum(-1) / finger_valid.sum(-1).clamp_min(1)
    known = (finger_valid.float().mean(-1) >= 0.5) & wrist_valid.any(-1)
    scores = F.pad(speed + finger, (1, 0)).cpu().numpy()
    known = F.pad(known, (1, 0)).cpu().numpy()
    activity = (angles.reshape(*angles.shape[:2], 2, 15) *
                finger_valid.reshape(*finger_valid.shape[:2], 2, 15)).mean(-1)
    activity = F.pad(activity + (wrist[:, 1:] - wrist[:, :-1]).norm(dim=-1) * wrist_valid,
                     (0, 0, 1, 0)).cpu().numpy()
    results = []
    for score, valid, act, length in zip(scores, known, activity, lengths.tolist()):
        score, valid = score[:length], valid[:length]
        if len(score) < 8 or valid.sum() < 5:
            results.append(([], act[:length]))
            continue
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(score, (2, 2), mode="edge"), 5), axis=-1)
        scale = np.quantile(smooth[valid], 0.8) - np.quantile(smooth[valid], 0.2)
        candidates = []
        for t in range(3, length - 3):
            window = smooth[t - 3:t + 4]
            confidence = (window.max() - smooth[t]) / max(scale, 0.02)
            if valid[t - 2:t + 3].all() and smooth[t] == window.min() and confidence >= 0.25:
                candidates.append((min(1.0, float(confidence)), t))
        chosen = []
        for _, t in sorted(candidates, reverse=True):
            if all(abs(t - s) >= round(0.3 * fps) for s in chosen):
                chosen.append(t)
        results.append((sorted(chosen), act[:length]))
    return results


def span(k, low, high, rng):
    return min(k, max(1, round(k * rng.uniform(low, high))))


def window(k, n, rng, edge=0):
    if n + 2 * edge > k:
        return slice(0, k)
    left = int(rng.integers(edge, k - n - edge + 1))
    return slice(left, left + n)


def proposal(family, available, events, activity, patch, rng, fps):
    k, joints = available.shape
    hidden = np.zeros_like(available)
    fallback = False
    if family == "ham":
        first = PARTS[int(rng.integers(1, 3))].start
        fingers = rng.choice(5, int(rng.integers(1, 3)), replace=False)
        chain = (first + 3 * fingers[:, None] + np.arange(3)).ravel()
        region = slice(0, k) if rng.random() < 0.30 else window(k, span(k, .25, .60, rng), rng)
        hidden[region, chain] = True
    elif family == "cam":
        side = int(rng.integers(2))
        slots = PARTS[side + 1] if rng.random() < 0.8 else list(ARM[side])
        count = min(k - 1, span(k, .20, .50, rng))
        starts = []
        for start in range(k - count + 1):
            visible = np.concatenate((available[:start, PARTS[side + 1]],
                                      available[start + count:, PARTS[side + 1]]))
            if count and visible.any():
                starts.append(start)
        if starts:
            activity_weight = np.array([activity[s * patch:(s + count) * patch].sum()
                                        for s in starts])
            activity_weight += max(float(activity_weight.max()) * .1, 1e-4)
            start = int(rng.choice(starts, p=activity_weight / activity_weight.sum()))
            hidden[start:start + count, slots] = True
    elif family == "spm":
        b = [0, *sorted(set(int(t // patch) for t in events if 0 < t // patch < k)), k]
        segments = [(lo, hi) for lo, hi in zip(b, b[1:])
                    if max(4, round(.4 * fps / patch)) <= hi-lo <= round(2 * fps / patch)
                    and (lo > 0 or hi < k)]
        rng.shuffle(segments)
        for lo, hi in segments[:int(rng.integers(1, 3))]:
            n = hi - lo
            if rng.random() < .7:
                anchors = [lo, hi - 1]
                if n >= 6:
                    anchors.append((lo + hi) // 2 + int(rng.integers(-1, 2)))
                hidden[lo:hi] = True
                hidden[anchors] = False
            else:
                n = max(1, n // 3)
                s = window(hi - lo, n, rng, edge=1)
                hidden[lo + s.start:lo + s.stop] = True
        fallback = not hidden.any()
    elif family == "tam":
        edges = list(set(int(t // patch) for t in events if 1 < t // patch < k - 1))
        rng.shuffle(edges)
        for t in edges[:int(rng.integers(1, 3))]:
            width = max(1, round(rng.uniform(.2, .6) * fps / patch))
            left = max(1, t - width // 2)
            right = min(k - 1, left + width)
            if not hidden[left - 1:right + 1].any():
                hidden[left:right] = True
        fallback = not hidden.any()
    elif family == "whole_joint":
        hidden[:, rng.choice(joints, max(1, round(joints * .3)), replace=False)] = True
    else:
        count = span(k, .15, .50, rng)
        region = window(k, count, rng)
        hidden[region, rng.choice(joints, int(rng.integers(3, 16)), replace=False)] = True
    if fallback:
        width = max(1, round(rng.uniform(.2, .6) * fps / patch))
        region = window(k, min(width, max(1, k-2)), rng, edge=1)
        hidden[region] = True
    return hidden & available, fallback


def matched_random(hidden, avail, rng):
    """Preserve target count and bounding temporal span by permuting joint identities in time."""
    times = np.flatnonzero(hidden.any(1))
    for _ in range(12):
        shift = int(rng.integers(-times[0], len(hidden) - times[-1]))
        result = np.zeros_like(hidden)
        for t in times:
            dest = t + shift
            options = np.where(avail[dest])[0]
            count = int(hidden[t].sum())
            if len(options) < count:
                break
            result[dest, rng.choice(options, count, replace=False)] = True
        else:
            return result
    # The original row counts are always feasible at their original times.
    result = np.zeros_like(hidden)
    for t in times:
        result[t, rng.choice(np.where(avail[t])[0], int(hidden[t].sum()), replace=False)] = True
    return result


def sample_masks(available, lengths, events, patch, opts, rng, fps=20):
    patches = available.unflatten(1, (-1, patch)).any(2).cpu().numpy()
    all_hidden = np.zeros_like(patches)
    control_rng = np.random.default_rng(int(rng.integers(2**63)))
    families, fallbacks, ratios, counts = [], [], [], []
    p = np.array([opts["probs"].get(f, 0.0) for f in FAMILIES], dtype=float)
    if p.min() < 0 or p.sum() <= 0:
        raise ValueError("Mask weights must be nonnegative and at least one must be positive")
    for i, (length, (candidate_events, activity)) in enumerate(zip(lengths.tolist(), events)):
        k = (length + patch - 1) // patch
        avail = patches[i, :k]
        n = int(avail.sum())
        ceiling = n - max(1, int(np.ceil(.2 * n)))
        family = str(rng.choice(FAMILIES, p=p / p.sum()))
        mode = opts.get("control", "structured")
        if mode == "whole_joint":
            family = mode
        bounds = candidate_events
        if opts.get("boundary") == "random":
            inner = np.arange(1, max(1, length-1))
            bounds = sorted(rng.choice(inner, min(len(inner), len(bounds)), replace=False))
        elif opts.get("boundary") == "jitter":
            bounds = sorted(set(max(1, min(length-1, int(t + rng.integers(-2, 3))))
                                for t in bounds))
        hidden = np.zeros_like(avail)
        fallback = False
        for _ in range(8):
            hidden, fallback = proposal(family, avail, bounds, activity, patch, rng, fps)
            remaining = (avail & ~hidden).sum(axis=0)
            keeps_parts = all(remaining[s].sum() or not avail[:, s].any() for s in PARTS)
            if 2 <= hidden.sum() <= ceiling and keeps_parts:
                break
        else:
            fallback = True
            hidden.fill(False)
            # Protect a visible joint-patch per observed articulator.
            eligible = avail.copy()
            for s in PARTS:
                indices = np.flatnonzero(eligible[:, s].any(axis=1))
                if len(indices):
                    t = int(rng.choice(indices))
                    eligible[t, s.start + int(rng.choice(np.where(eligible[t, s])[0]))] = False
            options = np.flatnonzero(eligible)
            count = min(max(2, int(n * .2)), ceiling, len(options))
            if count >= 2:
                hidden.flat[rng.choice(options, count, replace=False)] = True
        if mode == "random_matched" and hidden.any():
            restored = matched_random(hidden, avail, control_rng)
            for _ in range(12):
                if all((avail & ~restored)[:, s].any() or not avail[:, s].any() for s in PARTS):
                    hidden = restored
                    break
                restored = matched_random(hidden, avail, control_rng)
            else:
                fallback = True
        count = int(hidden.sum())
        counts.append(count)
        all_hidden[i, :k] = hidden
        families.append(family)
        fallbacks.append(fallback)
        ratios.append(count / max(n, 1))
    hidden = torch.from_numpy(all_hidden).to(available.device).repeat_interleave(patch, 1)
    return Mask(available & ~hidden, families, fallbacks, ratios, counts)
