"""Strict Versioned Pseudo-GT Schema (`pgt_v2`) & Contract Validators (P0.1).

Eliminates ALL schema mismatches identified in independent review (`docs/10 §8.1`):
  1. Explicit `doubt_body_cm` [T, 7, 3] for [Lsh, Rsh, Lel, Rel, Lwr, Rwr, Nose] in cm (higher = MORE uncertain).
  2. Explicit `doubt_hand_cm` [T, 2] (actual WiLoR <-> RTMW disagreement in cm, higher = MORE uncertain) SEPARATE
     from `hand_alpha` [T, 2] (confidence weight in [0, 1], higher = MORE confident)!
  3. Explicit 6-state `hand_state` enum distinguishing MISSING, OBSERVED, REPAIRED_BLUR, INTERP_GAP, REST_IDLE, BORDER.
  4. Explicit `hand_repaired` [T, 2] boolean mask, `face_occ_prob` [T, 2], `face_occ_source`, and `meta` provenance dict
     (schema_version, mode, window_source, source_frames, offset, fps, strides, K_hand, config_hash, checkpoint_hash,
      fk_max_wrist_err_cm).
  5. Strict loader for SLP training (`load_slp_sidecar`) that fails fast if uncertainty mode is requested on missing
     or incompatible schema instead of silently returning all zeros or inverted alpha!
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import hashlib
import json
from enum import IntEnum
import numpy as np
import torch

from slp.data.sign_smplx import feats133

SCHEMA_VERSION = "pgt_v2"
BODY_DOUBT_JOINTS = ("L_shoulder", "R_shoulder", "L_elbow", "R_elbow", "L_wrist", "R_wrist", "Nose")


class HandState(IntEnum):
    MISSING = 0       # Detector failed / occluded out of sight (MUST be masked in SLP uncertainty mode!)
    OBSERVED = 1      # Cleanly observed & consistent across WiLoR + RTMW
    REPAIRED_BLUR = 2 # Flagged blurry/discrepant and repaired via neighbor Slerp
    INTERP_GAP = 3    # Short missing gap filled via Slerp
    REST_IDLE = 4     # Hand visibly resting low/stationary (valid anatomical rest, NOT missing!)
    OUT_OF_BORDER = 5 # Hand cropped at frame border (MUST be masked in SLP uncertainty mode!)


# States where hand pose is unobserved/unreliable and should be masked in Ambient/masked SLP training
UNRELIABLE_HAND_STATES = (int(HandState.MISSING), int(HandState.INTERP_GAP), int(HandState.OUT_OF_BORDER))


def config_hash(cfg_dict):
    raw = json.dumps(cfg_dict, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def file_sha256(path):
    p = _Path(path)
    if not p.is_file():
        return "none"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def pack_pgt_v2(
    *,
    root_pose,
    body_pose,
    lhand_pose,
    rhand_pose,
    jaw_pose,
    expr,
    shape,
    doubt_body_cm,
    doubt_hand_cm,
    hand_alpha,
    hand_state,
    hand_repaired,
    doubt_face,
    face_occ_prob,
    trunk_M=None,
    focal_px=0.0,
    meta=None,
):
    """Build and strictly validate a `pgt_v2` pose dictionary."""
    T = len(body_pose)
    out = dict(
        schema_version=SCHEMA_VERSION,
        smplx_root_pose=np.asarray(root_pose, np.float32).reshape(T, 3),
        smplx_body_pose=np.asarray(body_pose, np.float32).reshape(T, 63),
        smplx_lhand_pose=np.asarray(lhand_pose, np.float32).reshape(T, 45),
        smplx_rhand_pose=np.asarray(rhand_pose, np.float32).reshape(T, 45),
        smplx_jaw_pose=np.asarray(jaw_pose, np.float32).reshape(T, 3),
        smplx_expr=np.asarray(expr, np.float32).reshape(T, -1)[:, :10],
        smplx_shape=np.asarray(shape, np.float32).reshape(T, -1)[:, :10],
        # Explicit uncertainty fields (higher = MORE uncertain!)
        doubt_body_cm=np.asarray(doubt_body_cm, np.float32).reshape(T, 7, 3),
        doubt_body_joints=BODY_DOUBT_JOINTS,
        doubt_hand_cm=np.asarray(doubt_hand_cm, np.float32).reshape(T, 2),
        doubt_face=np.asarray(doubt_face, np.float32).reshape(T, 3),
        face_occ_prob=np.asarray(face_occ_prob, np.float32).reshape(T, 2),
        # Explicit confidence weight (higher = MORE confident!)
        hand_alpha=np.asarray(hand_alpha, np.float32).reshape(T, 2),
        hand_state=np.asarray(hand_state, np.int8).reshape(T, 2),
        hand_repaired=np.asarray(hand_repaired, bool).reshape(T, 2),
        focal_px=np.float32(focal_px),
        meta=dict(meta or {}),
    )
    if trunk_M is not None:
        out["trunk_M"] = np.asarray(trunk_M, np.float32).reshape(T, 3, 3)
    # Backward-compatible aliases explicitly matching v3 semantics (never inverted!)
    out["doubt_body"] = out["doubt_body_cm"]
    out["doubt_hand"] = out["doubt_hand_cm"]
    out["face_occ"] = out["face_occ_prob"]
    validate_pgt_v2(out)
    return out


def validate_pgt_v2(d):
    """Fail-fast contract validation for `pgt_v2` pose exports."""
    assert d.get("schema_version") == SCHEMA_VERSION, f"Expected schema {SCHEMA_VERSION}, got {d.get('schema_version')}"
    T = len(d["smplx_body_pose"])
    assert T > 0, "Empty pose sequence"
    for k, shp in (
        ("smplx_root_pose", (T, 3)),
        ("smplx_body_pose", (T, 63)),
        ("smplx_lhand_pose", (T, 45)),
        ("smplx_rhand_pose", (T, 45)),
        ("smplx_jaw_pose", (T, 3)),
        ("smplx_expr", (T, 10)),
        ("smplx_shape", (T, 10)),
        ("doubt_body_cm", (T, 7, 3)),
        ("doubt_hand_cm", (T, 2)),
        ("hand_alpha", (T, 2)),
        ("hand_state", (T, 2)),
        ("hand_repaired", (T, 2)),
        ("doubt_face", (T, 3)),
        ("face_occ_prob", (T, 2)),
    ):
        assert k in d, f"Missing required key {k}"
        arr = np.asarray(d[k])
        assert arr.shape == shp, f"Shape mismatch for {k}: {arr.shape} != {shp}"
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), f"Non-finite values in {k}"

    assert (d["doubt_body_cm"] >= 0).all(), "doubt_body_cm must be >= 0"
    assert (d["doubt_hand_cm"] >= 0).all(), "doubt_hand_cm must be >= 0"
    assert (d["hand_alpha"] >= 0).all() and (d["hand_alpha"] <= 1.0001).all(), "hand_alpha must be in [0, 1]"
    assert (d["face_occ_prob"] >= 0).all() and (d["face_occ_prob"] <= 1.0001).all(), "face_occ_prob must be in [0, 1]"
    valid_st = {int(s) for s in HandState}
    assert set(np.unique(d["hand_state"]).tolist()).issubset(valid_st), f"Invalid hand_state values: {np.unique(d['hand_state'])}"
    # Sanity invariant: unobserved states (MISSING / OUT_OF_BORDER) must NEVER have higher confidence alpha than OBSERVED!
    miss = (d["hand_state"] == HandState.MISSING) | (d["hand_state"] == HandState.OUT_OF_BORDER)
    if miss.any():
        assert float(d["hand_alpha"][miss].max()) <= 0.15, "Unobserved hand has high hand_alpha!"
        assert float(d["doubt_hand_cm"][miss].min()) >= 2.0, "Unobserved hand has suspiciously low doubt_hand_cm!"
    return True


def verify_export_fk(fk_cpu, d, target_wrists_tr=None):
    """Run SMPL-X FK directly on exported 133D pose to verify finite geometry and measure wrist tracking residual."""
    f133 = feats133(d)
    with torch.no_grad():
        J, Lh, Rh = (x.numpy().astype(np.float32) for x in fk_cpu(f133, normalised=False))
    assert np.isfinite(J).all() and np.isfinite(Lh).all() and np.isfinite(Rh).all(), "Non-finite FK output!"
    # Bone-length sanity (forearm 18->20 and 19->21 in [0.18, 0.34] m on SOKE_SHAPE)
    fl = np.linalg.norm(J[:, 20] - J[:, 18], axis=-1)
    fr = np.linalg.norm(J[:, 21] - J[:, 19], axis=-1)
    assert float(fl.min()) > 0.15 and float(fr.min()) > 0.15, f"Degenerate forearm length: L={fl.min():.3f}, R={fr.min():.3f}"
    stats = dict(fk_ok=True, forearm_l_cm=float(fl.mean() * 100.0), forearm_r_cm=float(fr.mean() * 100.0))
    if target_wrists_tr is not None:
        # Compare exported 133D wrists (aligned to shoulders midpoint) vs target_wrists_tr [T, 2, 3]
        sh = 0.5 * (J[:, 16] + J[:, 17])
        w_exp = J[:, [20, 21]] - sh[:, None]
        err = np.linalg.norm(w_exp - target_wrists_tr, axis=-1) * 100.0
        stats["fk_med_wrist_err_cm"] = float(np.median(err))
        stats["fk_p95_wrist_err_cm"] = float(np.percentile(err, 95))
    return stats


def load_slp_sidecar(d, require_uncertainty=False):
    """Strict schema-aware reader for SLP training (`hac_relflow.py` / `downstream_slp.py`).

    Returns `(body_doubt [T] in [0,1], hand_mask_bad [T,2] bool, hand_doubt [T,2] in [0,1], face_occ [T] in [0,1])`.
    Convention: higher `body_doubt` / `hand_doubt` / `face_occ` ALWAYS means HIGHER uncertainty (LOWER loss weight!).
    Raises ValueError if `require_uncertainty=True` and the file lacks valid schema fields (prevents silent v5 bug!).
    """
    T = len(d["smplx_body_pose"])
    ver = d.get("schema_version", None)

    if ver == SCHEMA_VERSION:
        validate_pgt_v2(d)
        db = d["doubt_body_cm"]  # [T, 7, 3], wrists at 4:6
        body_doubt = np.clip((db[:, 4:6, 2].mean(1) - 1.5) / 4.0, 0.0, 1.0).astype(np.float32)
        st = d["hand_state"]
        hand_bad = np.isin(st, UNRELIABLE_HAND_STATES)
        dh_cm = d["doubt_hand_cm"]
        hand_doubt = np.clip(dh_cm / 8.0, 0.0, 1.0).astype(np.float32)
        # Ensure unreliable states ALWAYS get maximum doubt >= 0.85
        hand_doubt = np.where(hand_bad, np.maximum(hand_doubt, 0.85), hand_doubt).astype(np.float32)
        face_occ = np.clip(d["face_occ_prob"][:, 1], 0.0, 1.0).astype(np.float32)
        return body_doubt, hand_bad, hand_doubt, face_occ

    # Legacy v3 support (strictly checked! Rejects broken legacy v4/v5 files that lack `doubt_body` or invert `doubt_hand`!)
    if "doubt_body" in d and "doubt_hand" in d and "hand_repaired" in d:
        db = np.asarray(d["doubt_body"], np.float32)
        if db.ndim != 3 or db.shape[1] != 7:
            raise ValueError(f"Unsupported legacy doubt_body shape {db.shape}; re-export with schema {SCHEMA_VERSION}")
        body_doubt = np.clip((db[:, 4:6, 2].mean(1) - 1.5) / 4.0, 0.0, 1.0).astype(np.float32)
        st = np.asarray(d["hand_state"], np.int8)
        # In legacy v3: state 0=unseen/rest, 1=seen, 2=flagged/unrepaired, 3=repaired
        hand_bad = (st == 2) | (st == 0)
        dh = np.clip(np.asarray(d["doubt_hand"], np.float32) / 8.0, 0.0, 1.0)
        focc = np.asarray(d.get("face_occ", np.zeros((T, 2))), np.float32)
        face_occ = np.clip(focc[:, 1], 0.0, 1.0).astype(np.float32)
        return body_doubt, hand_bad, dh.astype(np.float32), face_occ

    if require_uncertainty:
        raise ValueError(
            f"Pose dict (keys={sorted(d.keys())}) does not follow schema '{SCHEMA_VERSION}' or verified v3 schema; "
            f"refusing to silently zero out uncertainty or read inverted hand alpha!"
        )
    return (
        np.full(T, 0.5, np.float32),
        np.zeros((T, 2), bool),
        np.zeros((T, 2), np.float32),
        np.zeros(T, np.float32),
    )
