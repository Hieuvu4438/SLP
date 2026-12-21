"""4-Pillar Anti-Gaming Realism, Physical, and Simultaneous 4-Chereme Binding Diagnostics for CAF-Sign."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from slp.evaluation import evaluate
from slp.evaluation.metrics import dtw_cost, dtw_path, pairwise_part_cost
from slp.evaluation.smplx_fk import UPPER_BODY_IDX

from .geometry import KinemaSMPLX, extract_chereme_state

SOKE_METRICS = [
    "soke_dtw_jpe_body",
    "soke_dtw_jpe_hand",
    "soke_dtw_jpe_all",
    "soke_dtw_pa_jpe_body",
    "soke_dtw_pa_jpe_body_ua",
    "soke_dtw_pa_jpe_hand",
    "soke_speed_ratio_body",
    "soke_speed_ratio_hand",
    "soke_accel_ratio_body",
    "soke_accel_ratio_hand",
]


def _chereme_binding_clip(
    pr_body: np.ndarray,
    pr_lh: np.ndarray,
    pr_rh: np.ndarray,
    gt_body: np.ndarray,
    gt_lh: np.ndarray,
    gt_rh: np.ndarray,
) -> dict[str, float]:
    """Compute simultaneous 4-chereme same-frame coverage (Location x Orientation x Handshape x Bimanual)
    within +/-12% normalized temporal phase across 25 uniform reference phases (matching proposal12 protocol)."""

    def _feat(body: np.ndarray, lh: np.ndarray, rh: np.ndarray):
        # body: [T, 12, 3], wrists are indices 5 (L) and 6 (R); neck is 0
        wrist = body[:, [5, 6]] - body[:, 0:1]  # [T, 2, 3]
        hands = np.stack([lh, rh], axis=1)      # [T, 2, 21, 3]
        n = np.cross(hands[:, :, 5] - hands[:, :, 0], hands[:, :, 17] - hands[:, :, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        pts = hands[:, :, ::4]  # [T, 2, 6, 3] (wrist + 5 fingertips)
        ii, jj = np.triu_indices(6, 1)
        shape = np.linalg.norm(pts[:, :, ii] - pts[:, :, jj], axis=-1)  # [T, 2, 15]
        return wrist, n, shape

    pw, po, ps = _feat(pr_body, pr_lh, pr_rh)
    gw, go, gs = _feat(gt_body, gt_lh, gt_rh)

    ix = np.linspace(0.08, 0.92, 25)
    bins = np.round(ix * (len(gw) - 1)).astype(int)
    ok = np.abs(ix[:, None] - np.linspace(0.0, 1.0, len(pw))[None]) <= 0.12

    dw = gw[bins, None] - pw[None]
    do = go[bins, None] - po[None]
    ds = gs[bins, None] - ps[None]

    loc = np.linalg.norm(dw, axis=-1) / 0.12                     # [25, Tp, 2]
    ori = np.linalg.norm(do, axis=-1) / (2.0 * np.sin(np.pi / 8))
    shp = np.sqrt((ds * ds).mean(-1)) / 0.025
    rel = np.linalg.norm(dw[:, :, 1] - dw[:, :, 0], axis=-1) / 0.15  # [25, Tp]

    errs = np.stack([loc.max(2), ori.max(2), shp.max(2), rel], axis=2)  # [25, Tp, 4]
    errs[~ok] = np.inf
    sep = errs.min(1)        # [25, 4]
    same = errs.max(-1).min(1)  # [25]
    return {
        "bind_loc_pct": float(100.0 * (sep[:, 0] <= 1.0).mean()),
        "bind_ori_pct": float(100.0 * (sep[:, 1] <= 1.0).mean()),
        "bind_shp_pct": float(100.0 * (sep[:, 2] <= 1.0).mean()),
        "bind_rel_pct": float(100.0 * (sep[:, 3] <= 1.0).mean()),
        "bind_same4_pct": float(100.0 * (same <= 1.0).mean()),
        "bind_same4_strict_pct": float(100.0 * (same <= 0.8).mean()),
    }


@torch.no_grad()
def compute_full_diagnostics(
    preds: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    fk: KinemaSMPLX,
    *,
    preds_draw2: Sequence[np.ndarray] | None = None,
    subsample_anatomy: int = 150,
    fps: float = 25.0,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Compute realism, 5-defect physical, wrist/palm/landmark anatomy, duration tertiles, and 4-chereme binding."""
    dev = torch.device(device) if device is not None else next(fk.buffers()).device
    n = len(preds)

    # Duration overall + short/medium/long tertiles (checks duration regression-to-mean!)
    gt_lens = np.asarray([len(t) for t in targets], dtype=np.float64)
    pr_lens = np.asarray([len(p) for p in preds], dtype=np.float64)
    q33, q67 = np.percentile(gt_lens, [33.3, 66.7])
    m_sh = gt_lens <= q33
    m_md = (gt_lens > q33) & (gt_lens <= q67)
    m_lg = gt_lens > q67

    out: dict[str, float] = {
        "dur_mae_frames": float(np.abs(pr_lens - gt_lens).mean()),
        "dur_len_ratio": float(pr_lens.mean() / gt_lens.mean()),
        "dur_ratio_short": float(pr_lens[m_sh].mean() / gt_lens[m_sh].mean()) if m_sh.any() else 1.0,
        "dur_ratio_med": float(pr_lens[m_md].mean() / gt_lens[m_md].mean()) if m_md.any() else 1.0,
        "dur_ratio_long": float(pr_lens[m_lg].mean() / gt_lens[m_lg].mean()) if m_lg.any() else 1.0,
    }

    sub = np.linspace(0, n - 1, min(int(subsample_anatomy), n), dtype=int).tolist()
    acc: dict[str, list[float]] = {k: [] for k in (
        "amp_ratio_body", "amp_ratio_wrist", "amp_ratio_hand", "amp_ratio_palm_so3", "handshape_var_ratio",
        "peak90_ratio_body", "peak90_ratio_wrist", "peak90_ratio_hand",
        "jerk_wrist_ratio", "hf_gt4Hz_pwr_ratio", "hf_gt4Hz_hann_ratio", "lf_lt3Hz_amp_ratio",
        "biman_vec_err_cm", "idle_lhand_lift_cm",
        "wrist_err_cm", "hand_nose_err_cm", "palm_orient_deg", "finger_canon_cm",
        "bind_loc_pct", "bind_ori_pct", "bind_shp_pct", "bind_rel_pct", "bind_same4_pct", "bind_same4_strict_pct",
        "seel_all_54_pelvis",
    )}
    div_cm: list[float] = []

    def _stats(seq: np.ndarray):
        t = torch.as_tensor(np.asarray(seq, dtype=np.float32), device=dev).unsqueeze(0)
        j76, lh21, rh21 = fk.forward_soke(t, chunk=1024)
        st = extract_chereme_state(j76, lh21, rh21)
        return (
            st["body"][0].cpu().numpy(),       # [T, 12, 3]
            st["landmarks"][0].cpu().numpy(),  # [T, 7, 3]
            st["lhand"][0].cpu().numpy(),      # [T, 21, 3]
            st["rhand"][0].cpu().numpy(),      # [T, 21, 3]
            st["palm_rot"][0].cpu().numpy(),   # [T, 2, 3, 3]
            st["lhand_c"][0].cpu().numpy(),    # [T, 21, 3]
            st["rhand_c"][0].cpu().numpy(),    # [T, 21, 3]
            j76[0].cpu().numpy(),              # [T, 76, 3]
            lh21[0].cpu().numpy(),             # [T, 21, 3]
            rh21[0].cpu().numpy(),             # [T, 21, 3]
        )

    def _std_pk(x: np.ndarray) -> tuple[float, float]:
        f = x.reshape(len(x), -1)
        rad = np.sqrt(((f - f.mean(0, keepdims=True)) ** 2).mean(-1) + 1e-10)
        return float(np.sqrt((rad ** 2).mean())), float(np.percentile(rad, 90))

    def _spec(x: np.ndarray) -> tuple[float, float, float]:
        n_f = len(x)
        xc = x - x.mean(0, keepdims=True)
        f = np.fft.rfftfreq(n_f, d=1.0 / 25.0)
        s = np.fft.rfft(xc, axis=0)
        p = (np.abs(s) ** 2).mean((1, 2)) / max(n_f, 1)
        s_lp = s.copy()
        s_lp[f > 3.0] = 0
        xlp = np.fft.irfft(s_lp, n=n_f, axis=0)
        # Boundary-leakage-free Hann-windowed linearly detrended periodogram at true corpus FPS
        if n_f >= 4:
            t_lin = np.linspace(-1.0, 1.0, n_f, dtype=np.float64)[:, None, None]
            slope = (t_lin * xc).sum(axis=0, keepdims=True) / max(float((t_lin ** 2).sum()), 1e-12)
            xd = xc - slope * t_lin
            win = np.hanning(n_f)[:, None, None]
            f_h = np.fft.rfftfreq(n_f, d=1.0 / float(fps))
            s_h = np.fft.rfft(xd * win, axis=0)
            p_h = (np.abs(s_h) ** 2).mean((1, 2)) / max(float((win ** 2).sum()), 1e-12)
            hf_hann = float(p_h[f_h > 4.0].sum())
        else:
            hf_hann = 0.0
        return float(p[f > 4.0].sum()), float(np.sqrt((xlp ** 2).sum(-1).mean())), hf_hann

    for i in sub:
        pb, plm, plh, prh, ppalm, plhc, prhc, pj76, pl21, pr21 = _stats(preds[i])
        gb, glm, glh, grh, gpalm, glhc, grhc, gj76, gl21, gr21 = _stats(targets[i])

        # Dispersion & Peak90 ratios
        sb_p, pkb_p = _std_pk(pb); sb_g, pkb_g = _std_pk(gb)
        sw_p, pkw_p = _std_pk(plm); sw_g, pkw_g = _std_pk(glm)
        shw_p, _ = _std_pk(np.concatenate([plh, prh], axis=1))
        shw_g, _ = _std_pk(np.concatenate([glh, grh], axis=1))
        sp_p, _ = _std_pk(ppalm); sp_g, _ = _std_pk(gpalm)
        shc_p, pkh_p = _std_pk(np.concatenate([plhc, prhc], axis=1))
        shc_g, pkh_g = _std_pk(np.concatenate([glhc, grhc], axis=1))

        acc["amp_ratio_body"].append(sb_p / max(sb_g, 1e-4))
        acc["amp_ratio_wrist"].append(sw_p / max(sw_g, 1e-4))
        acc["amp_ratio_hand"].append(shw_p / max(shw_g, 1e-4))
        acc["amp_ratio_palm_so3"].append(sp_p / max(sp_g, 1e-4))
        acc["handshape_var_ratio"].append(shc_p / max(shc_g, 1e-4))
        acc["peak90_ratio_body"].append(pkb_p / max(pkb_g, 1e-4))
        acc["peak90_ratio_wrist"].append(pkw_p / max(pkw_g, 1e-4))
        acc["peak90_ratio_hand"].append(pkh_p / max(pkh_g, 1e-4))

        # Physical audit (wrists rel neck = indices 5,6 minus index 0)
        pwr = pb[:, [5, 6]] - pb[:, 0:1]
        gwr = gb[:, [5, 6]] - gb[:, 0:1]
        if len(pwr) >= 6 and len(gwr) >= 6:
            acc["jerk_wrist_ratio"].append(
                float(np.linalg.norm(np.diff(pwr, n=3, axis=0), axis=-1).mean() / max(np.linalg.norm(np.diff(gwr, n=3, axis=0), axis=-1).mean(), 1e-6))
            )
        hp, lp, hhp = _spec(pwr); hg, lg, hhg = _spec(gwr)
        acc["hf_gt4Hz_pwr_ratio"].append(hp / max(hg, 1e-7))
        acc["hf_gt4Hz_hann_ratio"].append(hhp / max(hhg, 1e-7))
        acc["lf_lt3Hz_amp_ratio"].append(lp / max(lg, 1e-4))

        idx_lin = np.linspace(0, len(pwr) - 1, len(gwr)).round().astype(int)
        pwa = pwr[idx_lin]
        acc["biman_vec_err_cm"].append(float(np.linalg.norm((pwa[:, 0] - pwa[:, 1]) - (gwr[:, 0] - gwr[:, 1]), axis=-1).mean() * 100.0))
        im = gwr[:, 0, 1] < -0.35
        if im.sum() >= 3:
            acc["idle_lhand_lift_cm"].append(float((pwa[im, 0, 1] - gwr[im, 0, 1]).mean() * 100.0))

        # DTW-aligned anatomical errors
        cb = pairwise_part_cost(pj76, gj76, UPPER_BODY_IDX, "root")
        pi, ti = dtw_path(cb)
        acc["wrist_err_cm"].append(float(100.0 * np.linalg.norm(pb[pi][:, [5, 6]] - gb[ti][:, [5, 6]], axis=-1).mean()))
        acc["hand_nose_err_cm"].append(float(100.0 * np.abs(np.linalg.norm(plm[pi, :2], axis=-1) - np.linalg.norm(glm[ti, :2], axis=-1)).mean()))
        # Palm normal angle (col 2 of palm_rot)
        pn_p, pn_g = ppalm[pi, :, :, 2], gpalm[ti, :, :, 2]
        ang = np.degrees(np.arccos(np.clip((pn_p * pn_g).sum(-1), -1.0, 1.0))).mean()
        acc["palm_orient_deg"].append(float(ang))
        fc = 50.0 * (np.linalg.norm(plhc[pi] - glhc[ti], axis=-1).mean() + np.linalg.norm(prhc[pi] - grhc[ti], axis=-1).mean())
        acc["finger_canon_cm"].append(float(fc))

        # 54-joint pelvis-relative whole-body active DTW (12 UB + 21 LH + 21 RH)
        p54 = np.concatenate([pj76[:, UPPER_BODY_IDX], pl21, pr21], axis=1) - pj76[:, :1]
        g54 = np.concatenate([gj76[:, UPPER_BODY_IDX], gl21, gr21], axis=1) - gj76[:, :1]
        c54 = np.sqrt(((p54[:, None] - g54[None]) ** 2).sum(-1)).mean(-1)
        acc["seel_all_54_pelvis"].append(float(dtw_cost(c54)[0]))

        # Simultaneous 4-chereme binding
        bind = _chereme_binding_clip(pb, pl21, pr21, gb, gl21, gr21)
        for bk, bv in bind.items():
            acc[bk].append(bv)

        if preds_draw2 is not None:
            pb2 = _stats(preds_draw2[i])[0]
            pwr2 = pb2[:, [5, 6]] - pb2[:, 0:1]
            nm = min(len(pwr), len(pwr2))
            div_cm.append(float(100.0 * np.linalg.norm(pwr[:nm] - pwr2[:nm], axis=-1).mean()))

    for k, vals in acc.items():
        if vals:
            out[k] = float(np.mean(vals))
    if div_cm:
        out["draw_diversity_wrist_cm"] = float(np.mean(div_cm))
    return out


def score_siclip_val(corpus: str, npz_path: Path, out_json: Path, tag: str = "caf_sign") -> dict[str, float]:
    """Score val archive with independent released MaDiS SiCLIP checkpoint (read-only evaluator)."""
    subprocess.run(
        [
            "third_party/MaDiS/.venv/bin/python",
            "configs/experiments/morae_slp/score_ssl_siclip.py",
            "--corpus",
            corpus,
            "--archive",
            f"{tag}={npz_path}",
            "--output",
            str(out_json),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return json.loads(out_json.read_text())["scores"][tag]["recall"]


def evaluate_val_predictions(
    corpus: str,
    ids: Sequence[str],
    preds: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    fk: KinemaSMPLX,
    out_dir: Path,
    tag: str,
    *,
    preds_draw2: Sequence[np.ndarray] | None = None,
    run_siclip: bool = True,
) -> dict[str, float]:
    """Run full 4-pillar val evaluation: official SOKE + realism/physical + chereme binding + SiCLIP."""
    scores = evaluate(list(preds), list(targets), SOKE_METRICS)
    scores.update(
        compute_full_diagnostics(
            preds, targets, fk, preds_draw2=preds_draw2, fps=(24.0 if corpus == "how2sign" else 25.0)
        )
    )
    if run_siclip:
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{tag}_tmp.npz"
        clip_json = out_dir / f"{tag}_siclip_tmp.json"
        np.savez(npz_path, **dict(zip(ids, preds, strict=True)))
        try:
            scores.update(score_siclip_val(corpus, npz_path, clip_json, tag=tag))
        finally:
            npz_path.unlink(missing_ok=True)
            clip_json.unlink(missing_ok=True)
    return scores
