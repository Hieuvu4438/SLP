"""Locked Dataset Manifests, Duplicate/Leakage Guards & Paired Bootstrap Utilities (P0.4).

Locks exact evaluation cohorts and eliminates data contamination found in independent audit (`docs/10 §3.1, §5`):
  - How2Sign val unseen 1-3: excludes BOTH pixel-identical front==side duplicates (`3HCjTYIijec_9-2-rgb_front` AND
    `3HCjTYIijec_14-2-rgb_front`), leaving exactly 83 clean clips across 48 distinct source videos!
  - Source-video / sign / sentence-pair grouping for 10,000-resample paired bootstrap 95% CIs (seed=209).
  - Auditable manifest dump (JSON with clip list, signer IDs, source videos, SHA-256 hash).
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import hashlib
import json
import numpy as np

from clips import OUT, corpus, how2sign_signer

# Both clips in How2Sign val verified by `review_09/duplicates.log` to have max per-frame |Front - Side| == 0.0 px!
H2S_DUPLICATE_FRONT_SIDE = frozenset({
    "3HCjTYIijec_9-2-rgb_front",
    "3HCjTYIijec_14-2-rgb_front",
})

UNSEEN_H2S_SIGNERS = frozenset({1, 2, 3})


def h2s_source_video(clip_name):
    """Extract underlying How2Sign source recording ID (strips `_<seg>-<cam>-rgb_front`)."""
    stem = clip_name.replace("-rgb_front", "").replace("-rgb_side", "")
    # Format is `<vid_id>_<seg>-<cam>`, where `<vid_id>` may itself contain underscores/hyphens
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else stem


def get_h2s_unseen_manifest(exclude_duplicates=True, require_two_cam=True):
    """Return locked clean How2Sign val unseen 1-3 manifest (83 clips / 48 source videos when require_two_cam=True & exclude_duplicates=True)."""
    tc_dir = OUT / "observations/how2sign/val/two_camera"
    rows = []
    for c in corpus("how2sign_pair", "val"):
        nm = c["name"]
        sg = how2sign_signer(nm)
        if sg not in UNSEEN_H2S_SIGNERS:
            continue
        if require_two_cam and not (tc_dir / f"{nm}.npz").exists():
            continue
        if exclude_duplicates and nm in H2S_DUPLICATE_FRONT_SIDE:
            continue
        rows.append(dict(name=nm, signer=int(sg), source_video=str(c["signer"]), video=str(c["video"]), fit=str(c["fit"])))
    rows.sort(key=lambda r: r["name"])
    sig = hashlib.sha256(json.dumps([r["name"] for r in rows]).encode()).hexdigest()[:16]
    return dict(
        cohort="how2sign_val_unseen123_clean" if exclude_duplicates else "how2sign_val_unseen123_raw",
        n_clips=len(rows),
        n_source_videos=len({r["source_video"] for r in rows}),
        excluded=sorted(H2S_DUPLICATE_FRONT_SIDE) if exclude_duplicates else [],
        manifest_sha256=sig,
        clips=rows,
    )


def paired_bootstrap_ci(vals_a, vals_b, group_ids, n_boot=10000, seed=209, agg="mean"):
    """Clustered paired bootstrap 95% CI for `agg(vals_a) - agg(vals_b)` resampling clusters with replacement.

    Args:
      vals_a, vals_b: 1D arrays of equal length N (one entry per sample/frame/clip).
      group_ids: length-N cluster labels (e.g., sign name, source_video, or sentence-pair index).
    Returns:
      dict(diff, lo, hi, mean_a, mean_b, n_groups, n_samples)
    """
    a = np.asarray(vals_a, np.float64)
    b = np.asarray(vals_b, np.float64)
    assert len(a) == len(b) == len(group_ids) and len(a) > 0
    uniq = sorted(set(group_ids))
    g2idx = {g: [] for g in uniq}
    for i, g in enumerate(group_ids):
        g2idx[g].append(i)
    g_a = [a[g2idx[g]] for g in uniq]
    g_b = [b[g2idx[g]] for g in uniq]
    ng = len(uniq)
    rng = np.random.default_rng(seed)

    if agg == "mean":
        sa = np.array([x.sum() for x in g_a], np.float64)
        sb = np.array([x.sum() for x in g_b], np.float64)
        cnt = np.array([len(x) for x in g_a], np.float64)
        idx = rng.integers(0, ng, size=(n_boot, ng))
        den = cnt[idx].sum(axis=1)
        diffs = (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / np.maximum(den, 1.0)
        ma, mb = float(a.mean()), float(b.mean())
    else:
        raise ValueError(f"Unsupported agg={agg}")

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=ma - mb, lo=float(lo), hi=float(hi), mean_a=ma, mean_b=mb, n_groups=ng, n_samples=len(a))


def save_locked_manifests(out_dir=None):
    out_dir = _Path(out_dir or (OUT / "v10_p0/manifests"))
    out_dir.mkdir(parents=True, exist_ok=True)
    h2s_m = get_h2s_unseen_manifest(exclude_duplicates=True)
    (out_dir / "how2sign_val_unseen123_clean.json").write_text(json.dumps(h2s_m, indent=2))
    print(f"Saved H2S manifest: {h2s_m['n_clips']} clips / {h2s_m['n_source_videos']} source videos (sha={h2s_m['manifest_sha256']})")
    return h2s_m


if __name__ == "__main__":
    save_locked_manifests()
