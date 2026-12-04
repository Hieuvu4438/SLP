"""Delete selected pose bands and measure their geometric effect through SOKE FK."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
from scipy.spatial.transform import Rotation
import torch

from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import stats_dir
from slp.fingertip_fk import SigningEndpointLoss
from spectral_audit import CUTOFFS, DATASETS, samples_for

# In feats133: ten body joints are parent-local joints neck through right wrist.
BLOCKS = {"arm_R": (2, 5, 7), "wrist_R": (9,), "fingers_R": tuple(range(25, 40)),
          "manual_R": (2, 5, 7, 9, *range(25, 40))}


def lowpass(axis_angle, fps, cutoff):
    """Filter two matrix columns, then decode a valid rotation by Gram-Schmidt."""
    orig = Rotation.from_rotvec(axis_angle.reshape(-1, 3))
    cols = orig.as_matrix()[..., :2].reshape(*axis_angle.shape[:-1], 3, 2)
    coeff = dct(cols, axis=0, norm="ortho")
    coeff[np.arange(len(cols)) * fps / (2 * len(cols)) > cutoff] = 0
    a, b = np.moveaxis(idct(coeff, axis=0, norm="ortho"), -1, 0)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b -= a * (a * b).sum(axis=-1, keepdims=True)
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    out = np.stack((a, b, np.cross(a, b)), axis=-1)
    reconstructed = Rotation.from_matrix(out.reshape(-1, 3, 3))
    geo = np.rad2deg((orig.inv() * reconstructed).magnitude())
    return reconstructed.as_rotvec().reshape(axis_angle.shape), geo


def distances(delta):
    value = torch.linalg.vector_norm(delta, dim=-1).numpy() * 100
    return value.mean(axis=1), np.quantile(value, .95, axis=1)


def run(out, root, limit):
    torch.set_num_threads(1)
    with torch.inference_mode():
        rig = SigningEndpointLoss(str(stats_dir())).eval()
        hand_mean = rig.pose_mean.reshape(-1, 3)[25:].numpy()
        mean, std = rig.mean.numpy(), rig.std.numpy()
        rng = np.random.default_rng(391)
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = ["dataset", "id", "group", "part", "cutoff", "rot_deg",
                  "wrist_cm", "tips_cm", "tips_p95_cm", "local_tips_cm", "local_tips_p95_cm"]
        with out.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            for dataset in DATASETS:
                for name, group, clip, fps, duration in samples_for(dataset, root, "train", limit, rng):
                    raw = feats133(clip)
                    if len(raw) < 2 * fps or not np.isfinite(raw).all():
                        continue
                    if duration and not .9 <= len(raw) / fps / duration <= 1.1:
                        continue
                    features = [raw]
                    rotation = raw[:, :120].reshape(-1, 40, 3)
                    offset = np.concatenate((np.zeros((10, 3)), hand_mean))
                    labels = []
                    for part, indices in BLOCKS.items():
                        for cutoff in CUTOFFS:
                            filtered, geo = lowpass(rotation[:, indices] + offset[list(indices)], fps, cutoff)
                            altered = raw.copy()
                            altered[:, :120].reshape(-1, 40, 3)[:, indices] = filtered - offset[list(indices)]
                            features.append(altered)
                            labels.append((part, cutoff, float(geo.mean())))
                    joints, tips, _ = rig.landmarks(torch.from_numpy((np.stack(features) - mean) / std))
                    wrist = joints[:, 21].reshape(len(features), -1, 1, 3)
                    tips = tips[:, 1].reshape(len(features), -1, 5, 3)
                    wrist_cm, _ = distances((wrist[1:] - wrist[:1]).squeeze(2))
                    tip_cm, tip_tail = distances((tips[1:] - tips[:1]).flatten(1, 2))
                    local_tip_cm, local_tip_tail = distances(
                        ((tips[1:] - wrist[1:]) - (tips[:1] - wrist[:1])).flatten(1, 2))
                    writer.writerows((dataset, name, group, *label, *values) for label, *values in zip(
                        labels, wrist_cm, tip_cm, tip_tail, local_tip_cm, local_tip_tail, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/processed/madis"))
    parser.add_argument("--limit", type=int, default=180)
    args = parser.parse_args()
    run(args.out, args.root, args.limit)
