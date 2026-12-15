"""affinity_v3 mask families on the SSL_SLP R1 frame grid (protocol 07 §10.3).

R1 keeps the SignRAE frame encoder, predictor, codec and flow and changes only the mask
geometry.  This policy is the drop-in replacement of ``ssl_slp.masking.MaskPolicy`` for the
affinity families: the *same* sampler as the core study (``families.sample_policy``) on a
``M[T, 40]`` frame grid (p = 1), placed in the R1 ``[B, T, 42]`` group mask with the two face
groups never hidden (manual-only, neutral face).  Velocity dependency closure is applied by the
frame model itself (``SignJEPA.channel_mask``: ``v_t`` hidden when ``x_t`` or ``x_{t-1}`` is).

The R severity bank is recalibrated at frame level with the core law (equal J/H/C_h/W/T
mixture draws, R absent) on R1 training crops, never copied from the patch-2 core bank.
"""

import hashlib
import json
from collections import defaultdict

import numpy as np
import torch

from ..pose import PARTS
from ..v2_controlled_native25 import masks as v2masks
from . import families as fam
from . import mask_audit
from .ssl_slp.data import N_GROUPS, N_MANUAL_GROUPS

GEOMETRY = "affinity_v3/frame-p1/v1"
# Families whose geometry needs nothing beyond the clip grid and the R bank.
SUPPORTED = {*fam.CORE, fam.BASELINE, "Hs", "F"}


def bank_sha256(bank):
    return hashlib.sha256(json.dumps(bank or {}, sort_keys=True).encode()).hexdigest()


class AffinityFramePolicy:
    """``MaskPolicy`` interface (``sample_batch`` / ``sha256`` / ``policy_name``) for R1."""

    is_legacy = False
    manual_only = True
    patch = 1

    def __init__(self, policy_name, weights, *, bank=None):
        self.policy_name = str(policy_name)
        self.weights = fam.validate_weights(weights)
        unsupported = sorted(set(self.weights) - SUPPORTED)
        if unsupported:
            raise ValueError(f"R1 frame policy cannot sample {unsupported} (needs core sidecars)")
        if "R" in self.weights and not (bank or {}).get("R"):
            raise ValueError("R needs the frame-level R severity bank (frame_random_bank)")
        self.bank = bank or {}
        self.sha256 = hashlib.sha256(json.dumps(
            {"geometry": GEOMETRY, "policy": self.policy_name,
             "weights": fam.weights_hash(self.weights), "bank": bank_sha256(self.bank)},
            sort_keys=True).encode()).hexdigest()

    def sample_clip(self, length, *, seed, draw_index, clip_id, offset, fps):
        observed = np.ones((int(length), N_MANUAL_GROUPS), dtype=bool)
        key = (int(seed), int(draw_index), str(clip_id), int(offset))
        draw = fam.sample_policy(observed, self.weights, key=key, fps=float(fps), patch=1,
                                 bank=self.bank)
        return draw, observed

    def sample_batch(self, lengths, *, seed, draw_index=0, meta=None, legacy_generator=None,
                     max_len=None):
        """``[B, T, 42]`` bool group mask (True = hidden) and per-clip geometry records."""
        del legacy_generator  # the affinity sampler is keyed, never stream-based
        b = len(lengths)
        t_max = int(max_len if max_len is not None else int(lengths.max()))
        gm = torch.zeros((b, t_max, N_GROUPS), dtype=torch.bool)
        records = []
        for i in range(b):
            length = int(lengths[i])
            item = (meta[i] if meta and i < len(meta) else None) or {}
            fps = float(item.get("effective_fps", 25.0))
            offset = int(item.get("crop_offset", 0))
            draw, observed = self.sample_clip(
                length, seed=seed, draw_index=draw_index,
                clip_id=item.get("clip_key") or item.get("sample_id") or f"idx_{i}",
                offset=offset, fps=fps)
            gm[i, :length, :N_MANUAL_GROUPS] = torch.from_numpy(draw.hidden)
            row, _ = mask_audit.record(draw, observed, fps=fps, patch=1)
            records.append(row | {"crop_offset": offset, "geometry": GEOMETRY})
        return gm, records


def frame_random_bank(split, indices, *, crop, draws, seed):
    """R severity bank at p = 1 from equal core-mixture draws on R1 training crops.

    Crop sizes follow ``PoseDataset`` (uniform in ``crop``, capped by the clip).  Bins use the
    v2 length bins read by ``v2.masks.select_bank``.
    """
    reference = fam.equal_mixture(fam.CORE)
    bank = defaultdict(list)
    for idx in indices:
        raw, meta = split.raw_pose(idx)
        clip_id = f"{meta['corpus']}/{meta['sample_id']}"
        for draw in range(draws):
            rng = v2masks.rng_for(seed, "frame-r-bank", clip_id, draw)
            k = min(len(raw), int(rng.integers(crop[0], crop[1] + 1)))
            observed = np.ones((k, N_MANUAL_GROUPS), dtype=bool)
            m = fam.sample_policy(observed, reference, key=(seed, "frame-r-bank", clip_id, draw),
                                  fps=float(meta["effective_fps"]), patch=1)
            target = m.hidden & observed
            bank[str(v2masks.length_bin(k))].append(
                [float(target.sum() / observed.sum()), *[int(target[:, p].sum()) for p in PARTS]])
    return {"R": dict(bank), "law": "equal J/H/C_h/W/T mixture (REF5), p=1, R absent",
            "draws": int(draws), "calibration_clips": len(indices)}
