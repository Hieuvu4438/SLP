"""Official-compatible SOKE evaluator, upstream parity verifier, dynamics & caption diagnostics.

Implements 04_SSL_SLP_MultiMask_Integration.md §1.2 & §7.4 and 05 §7.4, §8:
- Reports ALL four primary SOKE DTW metrics + BOTH PA-body conventions:
    * soke_dtw_jpe_body       (root pelvis aligned, 12 upper-body landmarks)
    * soke_dtw_jpe_hand       (wrist aligned, mean of L/R 21-landmark hands)
    * soke_dtw_pa_jpe_body_ua (Procrustes fit on 12 upper-body landmarks — repo primary)
    * soke_dtw_pa_jpe_body_full (Procrustes fit on full 144 joints, scored on 12 upper-body)
    * soke_dtw_pa_jpe_hand    (Procrustes fit on 21 hand landmarks, mean L/R)
- Also reports path-normalized DTW (m/step), path lengths, physical speed/accel ratios,
  static fraction, body-relative wrist/fingertip & bimanual errors, duration MAE/bias,
  neutral-vs-neutral reference track, and explicit unavailable SOKE B-T BLEU marker.
- Fail-closed validation: exact ID coverage, finite nonempty [T,133], neutral raw face check.
- Upstream parity check directly against third_party/SOKE/mGPT/metrics/dtw.py & human_models.py.
"""

from __future__ import annotations

import ast
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slp import geometry as so3
from slp.skeleton_fk import FEAT_TO_SMPLX, SkeletonFK

from ..data_and_masking.data import MANUAL_DIM, POSE_DIM, load_stats, neutral_face_normalized
from ..data_and_masking.masking import rng_for

SOKE_SHAPE = [
    -0.07284723, 0.1795129, -0.27608207, 0.135155, 0.10748172,
    0.16037364, -0.01616933, -0.03450319, 0.01369138, 0.01108842,
]

UPPER_BODY_IDX = [12, 16, 17, 18, 19, 20, 21, 59, 58, 57, 56, 55]
_LHAND = (
    [20, 37, 38, 39], 5361, [25, 26, 27], 4933, [28, 29, 30], 5058,
    [34, 35, 36], 5169, [31, 32, 33], 5286,
)
_RHAND = (
    [21, 52, 53, 54], 8079, [40, 41, 42], 7669, [43, 44, 45], 7794,
    [49, 50, 51], 7905, [46, 47, 48], 8022,
)
WRIST_SMPLX = (20, 21)
SPINE3_SMPLX = 9
HAND_TIPS = (4, 8, 12, 16, 20)


def _hand_regressor(J: np.ndarray, spec, n_verts: int) -> np.ndarray:
    rows = []
    for item in spec:
        if isinstance(item, list):
            rows.append(J[item])
        else:
            e = np.zeros((1, n_verts), dtype=J.dtype)
            e[0, item] = 1.0
            rows.append(e)
    return np.concatenate(rows, 0)


class SMPLXJoints:
    """Batched FK: normalized [T,133] -> (joints [T,144,3], lhand [T,21,3], rhand [T,21,3])."""

    def __init__(self, model_dir: str | Path, stats_dir: str | Path, device: str):
        import smplx

        self.device = device
        args = {
            k: False
            for k in (
                "create_global_orient", "create_body_pose", "create_left_hand_pose",
                "create_right_hand_pose", "create_jaw_pose", "create_leye_pose",
                "create_reye_pose", "create_betas", "create_expression", "create_transl",
            )
        }
        path = Path(model_dir).expanduser()
        ext = path.suffix[1:] if path.is_file() else "npz"
        if path.is_dir() and not (path / "smplx/SMPLX_NEUTRAL.npz").is_file():
            ext = "pkl"
        self.layer = smplx.create(
            str(path), "smplx", gender="NEUTRAL", use_pca=False, use_face_contour=True,
            num_betas=10, num_expression_coeffs=10, ext=ext, **args,
        ).to(self.device)
        self.layer.eval()
        J = self.layer.J_regressor.detach().cpu().numpy()
        nv = J.shape[1]
        self.lreg = torch.from_numpy(_hand_regressor(J, _LHAND, nv)).float().to(self.device)
        self.rreg = torch.from_numpy(_hand_regressor(J, _RHAND, nv)).float().to(self.device)
        mean, std = load_stats(stats_dir)
        self.mean = torch.from_numpy(mean).to(self.device)
        self.std = torch.from_numpy(std).to(self.device)
        self.neutral_face = torch.from_numpy(neutral_face_normalized(mean, std)).to(self.device)
        self.shape = torch.tensor(SOKE_SHAPE, device=self.device)

    @torch.no_grad()
    def __call__(self, feats_norm, chunk: int = 512, *, normalized: bool = True,
                 force_neutral_face: bool = False):
        f = torch.as_tensor(np.asarray(feats_norm), dtype=torch.float32, device=self.device)
        if normalized:
            # Matches upstream SOKE mGPT/data/H2S.py::feats2joints exact denormalization.
            f = f * self.std + self.mean
        if force_neutral_face:
            f = f.clone()
            f[..., MANUAL_DIM:] = 0.0
        outs = ([], [], [])
        for s in range(0, f.shape[0], chunk):
            x = f[s : s + chunk]
            T = x.shape[0]
            full = torch.cat([torch.zeros(T, 36, device=self.device), x], -1)
            z3 = torch.zeros(T, 3, device=self.device)
            o = self.layer(
                betas=self.shape.expand(T, -1),
                global_orient=full[:, :3],
                body_pose=full[:, 3:66],
                left_hand_pose=full[:, 66:111],
                right_hand_pose=full[:, 111:156],
                jaw_pose=full[:, 156:159],
                leye_pose=z3,
                reye_pose=z3,
                expression=full[:, 159:169],
            )
            outs[0].append(o.joints)
            outs[1].append(torch.einsum("jv,tvc->tjc", self.lreg, o.vertices))
            outs[2].append(torch.einsum("jv,tvc->tjc", self.rreg, o.vertices))
        return tuple(torch.cat(o, 0) for o in outs)


def dtw_cost_with_path(cost: np.ndarray) -> tuple[float, int]:
    """Minimum-cost DTW accumulated distance and exact optimal path length."""
    r, c = cost.shape
    acc = np.full((r + 1, c + 1), np.inf, dtype=np.float64)
    back = np.zeros((r + 1, c + 1), dtype=np.int8)  # 0=diag, 1=up, 2=left
    acc[0, 0] = 0.0
    for d in range(2, r + c + 1):
        i = np.arange(max(1, d - c), min(r, d - 1) + 1)
        j = d - i
        diag = acc[i - 1, j - 1]
        up = acc[i - 1, j]
        left = acc[i, j - 1]
        # Tie-breaking matches upstream SOKE: argmin([diag, up, left]).
        best = diag.copy()
        choice = np.zeros_like(i, dtype=np.int8)
        m1 = up < best
        best = np.where(m1, up, best)
        choice = np.where(m1, 1, choice)
        m2 = left < best
        best = np.where(m2, left, best)
        choice = np.where(m2, 2, choice)
        acc[i, j] = cost[i - 1, j - 1] + best
        back[i, j] = choice

    # Traceback exact path length.
    ci, cj, steps = r, c, 0
    while ci > 0 and cj > 0:
        steps += 1
        b = back[ci, cj]
        if b == 0:
            ci -= 1
            cj -= 1
        elif b == 1:
            ci -= 1
        else:
            cj -= 1
    return float(acc[r, c]), max(1, steps)


def dtw_cost(cost: np.ndarray) -> float:
    return dtw_cost_with_path(cost)[0]


def _procrustes_pairwise(gen: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Pairwise FP64 similarity Procrustes matching SOKE rigid_align."""
    n = gen.shape[1]
    mg, mr = gen.mean(1, keepdim=True), ref.mean(1, keepdim=True)
    a, b = gen - mg, ref - mr
    H = torch.einsum("inc,jnd->ijcd", a, b) / n
    U, S, Vh = torch.linalg.svd(H)
    R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    neg = torch.linalg.det(R) < 0
    if neg.any():
        S = S.clone()
        Vh = Vh.clone()
        S[..., -1] = torch.where(neg, -S[..., -1], S[..., -1])
        Vh[..., 2, :] = torch.where(neg[..., None], -Vh[..., 2, :], Vh[..., 2, :])
        R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    var = a.var(1, unbiased=False).sum(-1).clamp_min(1e-12)
    c = S.sum(-1) / var[:, None]
    cR = c[..., None, None] * R
    t = mr[None, :, 0, :] - torch.einsum("ijcd,id->ijc", cR, mg[:, 0, :])
    return torch.einsum("ijcd,ind->ijnc", cR, a + mg) + t[:, :, None, :]


def pairwise_part_cost(gen, ref, wanted=None, align: str = "root", chunk: int = 32) -> np.ndarray:
    """[Tg, Tr] SOKE frame-pair cost in FP64 (meters)."""
    gen = torch.as_tensor(gen, dtype=torch.float64)
    ref = torch.as_tensor(ref, dtype=torch.float64, device=gen.device)
    rows = []
    for s in range(0, gen.shape[0], chunk):
        g = gen[s : s + chunk]
        if align == "root":
            x = g[:, None] - g[:, None, :1] + ref[None, :, :1]
            x = x.expand(-1, ref.shape[0], -1, -1)
        elif align == "procrustes":
            x = _procrustes_pairwise(g, ref)
        else:
            raise ValueError(f"Unknown align mode {align!r}")
        y = ref[None].expand_as(x)
        if wanted is not None:
            x, y = x[:, :, wanted], y[:, :, wanted]
        rows.append(torch.sqrt(((x - y) ** 2).sum(-1)).mean(-1))
    return torch.cat(rows, 0).cpu().numpy()


def _motion_dynamics(joints: np.ndarray, lhand: np.ndarray, rhand: np.ndarray,
                     fps: float) -> dict[str, float]:
    """Physical hand+wrist speed (m/s), acceleration (m/s^2), and static fraction."""
    dt = 1.0 / max(float(fps), 1e-6)
    pts = np.concatenate(
        [
            joints[:, UPPER_BODY_IDX, :],
            lhand,
            rhand,
        ],
        axis=1,
    )  # [T, 54, 3]
    if len(pts) < 3:
        return {"speed": 0.0, "accel": 0.0, "static_fraction": 1.0}
    vel = np.linalg.norm(np.diff(pts, axis=0), axis=-1).mean(axis=-1) / dt
    acc = np.linalg.norm(np.diff(pts, n=2, axis=0), axis=-1).mean(axis=-1) / (dt * dt)
    return {
        "speed": float(vel.mean()),
        "accel": float(acc.mean()),
        "static_fraction": float(np.mean(vel < 0.02)),
    }


def score_joint_pair(gen_tuple, ref_tuple, *, fps: float = 25.0) -> dict[str, float]:
    """Compute all SOKE DTW metrics (both body PA conventions), path lengths, & dynamics."""
    gj, gl, gr = gen_tuple
    rj, rl, rr = ref_tuple

    c_body, p_body = dtw_cost_with_path(pairwise_part_cost(gj, rj, UPPER_BODY_IDX, "root"))
    c_all, p_all = dtw_cost_with_path(pairwise_part_cost(gj, rj, None, "root"))
    c_l, p_l = dtw_cost_with_path(pairwise_part_cost(gl, rl, None, "root"))
    c_r, p_r = dtw_cost_with_path(pairwise_part_cost(gr, rr, None, "root"))
    c_pa_ua, p_pa_ua = dtw_cost_with_path(
        pairwise_part_cost(gj[:, UPPER_BODY_IDX], rj[:, UPPER_BODY_IDX], None, "procrustes")
    )
    c_pa_full, p_pa_full = dtw_cost_with_path(
        pairwise_part_cost(gj, rj, UPPER_BODY_IDX, "procrustes")
    )
    c_pa_all, _ = dtw_cost_with_path(pairwise_part_cost(gj, rj, None, "procrustes"))
    c_pa_l, p_pa_l = dtw_cost_with_path(pairwise_part_cost(gl, rl, None, "procrustes"))
    c_pa_r, p_pa_r = dtw_cost_with_path(pairwise_part_cost(gr, rr, None, "procrustes"))
    c_pa_hand = 0.5 * (c_pa_l + c_pa_r)

    gj_np = gj.detach().cpu().numpy() if torch.is_tensor(gj) else np.asarray(gj)
    gl_np = gl.detach().cpu().numpy() if torch.is_tensor(gl) else np.asarray(gl)
    gr_np = gr.detach().cpu().numpy() if torch.is_tensor(gr) else np.asarray(gr)
    rj_np = rj.detach().cpu().numpy() if torch.is_tensor(rj) else np.asarray(rj)
    rl_np = rl.detach().cpu().numpy() if torch.is_tensor(rl) else np.asarray(rl)
    rr_np = rr.detach().cpu().numpy() if torch.is_tensor(rr) else np.asarray(rr)

    gdyn = _motion_dynamics(gj_np, gl_np, gr_np, fps)
    rdyn = _motion_dynamics(rj_np, rl_np, rr_np, fps)

    # Body-relative wrist & bimanual summaries (length-matched via linear time index).
    t_common = min(len(gj_np), len(rj_np))
    idx_g = np.linspace(0, len(gj_np) - 1, t_common, dtype=int)
    idx_r = np.linspace(0, len(rj_np) - 1, t_common, dtype=int)
    gw = gj_np[idx_g][:, WRIST_SMPLX, :] - gj_np[idx_g][:, SPINE3_SMPLX : SPINE3_SMPLX + 1, :]
    rw = rj_np[idx_r][:, WRIST_SMPLX, :] - rj_np[idx_r][:, SPINE3_SMPLX : SPINE3_SMPLX + 1, :]
    wrist_mm = float(np.linalg.norm(gw - rw, axis=-1).mean() * 1000.0)
    gbim = np.linalg.norm(gw[:, 0] - gw[:, 1], axis=-1)
    rbim = np.linalg.norm(rw[:, 0] - rw[:, 1], axis=-1)
    bimanual_mm = float(np.abs(gbim - rbim).mean() * 1000.0)

    return {
        "soke_dtw_jpe_body": c_body,
        "soke_dtw_jpe_hand": 0.5 * (c_l + c_r),
        "soke_dtw_jpe_all": c_all,
        "soke_dtw_pa_jpe_body_ua": c_pa_ua,
        "soke_dtw_pa_jpe_body_full": c_pa_full,
        "soke_dtw_pa_jpe_hand": c_pa_hand,
        "soke_dtw_pa_jpe_all": c_pa_all,
        "soke_dtw_pa_jpe_avg_full": (12.0 * c_pa_full + 42.0 * c_pa_hand) / 54.0,
        "soke_dtw_pa_jpe_avg_ua": (12.0 * c_pa_ua + 42.0 * c_pa_hand) / 54.0,
        "dtw_jpe_body_per_step": c_body / p_body,
        "dtw_jpe_hand_per_step": 0.5 * (c_l / p_l + c_r / p_r),
        "dtw_pathlen_all": float(p_all),
        "dtw_pathlen_body": float(p_body),
        "dtw_pathlen_hand": 0.5 * (p_l + p_r),
        "pred_speed": gdyn["speed"],
        "ref_speed": rdyn["speed"],
        "pred_accel": gdyn["accel"],
        "ref_accel": rdyn["accel"],
        "pred_static_fraction": gdyn["static_fraction"],
        "ref_static_fraction": rdyn["static_fraction"],
        "wrist_rel_mm": wrist_mm,
        "bimanual_mae_mm": bimanual_mm,
        "predicted_frames": int(len(gj_np)),
        "reference_frames": int(len(rj_np)),
        "duration_abs_err_s": abs(len(gj_np) - len(rj_np)) / max(float(fps), 1e-6),
        "duration_signed_err_s": (len(gj_np) - len(rj_np)) / max(float(fps), 1e-6),
    }


def is_uniform_native_clip(meta: dict[str, Any]) -> bool:
    """True iff the benchmark frame grid has uniform native spacing (no replication/subsampling)."""
    if meta.get("is_resampled_by_crop", False):
        return False
    src = np.asarray(meta.get("source_indices", ()), dtype=np.float64)
    if len(src) < 3:
        return False
    sfps = max(float(meta.get("source_fps", 25.0)), 1e-6)
    efps = max(float(meta.get("effective_fps", sfps)), 1e-6)
    dt = np.diff(src) / sfps
    return bool(np.allclose(dt, 1.0 / efps, atol=1e-6, rtol=0.0))


def benchmark_protocol_summary(
    metrics: dict[str, Any],
    *,
    corpus: str = "phoenix",
    madis_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Structured benchmark views for SOKE, SignNMFlow, MaDiS, and SEEL."""
    madis_src = madis_metrics if (corpus == "how2sign" and madis_metrics is not None) else metrics
    return {
        "SOKE": {
            "dtw_jpe_body": metrics["soke_dtw_jpe_body"],
            "dtw_jpe_hand": metrics["soke_dtw_jpe_hand"],
            "dtw_pa_jpe_body_fit_full": metrics["soke_dtw_pa_jpe_body_full"],
            "dtw_pa_jpe_body_fit_upper": metrics["soke_dtw_pa_jpe_body_ua"],
            "dtw_pa_jpe_hand": metrics["soke_dtw_pa_jpe_hand"],
            "dtw_pa_jpe_avg_full": metrics["soke_dtw_pa_jpe_avg_full"],
            "dtw_pa_jpe_avg_upper": metrics["soke_dtw_pa_jpe_avg_ua"],
            "bt_bleu4": metrics.get("bt_bleu_soke"),
        },
        "SignNMFlow": {
            "dtw_jpe_body": metrics["soke_dtw_jpe_body"],
            "dtw_jpe_hand": metrics["soke_dtw_jpe_hand"],
            "dtw_pa_jpe_body_fit_full": metrics["soke_dtw_pa_jpe_body_full"],
            "dtw_pa_jpe_body_fit_upper": metrics["soke_dtw_pa_jpe_body_ua"],
            "dtw_pa_jpe_hand": metrics["soke_dtw_pa_jpe_hand"],
            "bt_bleu4": metrics.get("bt_bleu_soke"),
        },
        "MaDiS": {
            "dtw_jpe_body": madis_src["soke_dtw_jpe_body"],
            "dtw_jpe_hand": madis_src["soke_dtw_jpe_hand"],
            "reference_rule": "madis_linspace_24fps" if corpus == "how2sign" else "native_same_as_soke",
            "siclip_r1": None,
            "siclip_r5": None,
            "siclip_r10": None,
            "sibleu4": "N/A (continuous generator)",
        },
        "SEEL": {
            "dtw_jpe_body": metrics["soke_dtw_jpe_body"],
            "dtw_jpe_hand": metrics["soke_dtw_jpe_hand"],
            "dtw_jpe_all": metrics["soke_dtw_jpe_all"],
            "siclip_r1": None,
        },
    }


def score_back_translation_soke(
    hypotheses: list[str],
    references: list[str],
    soke_root: str | Path,
    *,
    corpus: str = "phoenix",
    level: str | None = None,
) -> dict[str, Any]:
    """Compute exact SOKE release raw_corpus_bleu (char for CSL, word for PHOENIX/How2Sign)."""
    import importlib.util

    if len(hypotheses) != len(references) or not hypotheses:
        raise ValueError("hypotheses and references must be nonempty and equal length")
    use_level = level or ("char" if corpus == "csl" else "word")
    if use_level not in ("word", "char"):
        raise ValueError(f"BLEU level must be 'word' or 'char', got {use_level!r}")
    hyp = [" ".join(x) for x in hypotheses] if use_level == "char" else list(hypotheses)
    ref = [" ".join(x) for x in references] if use_level == "char" else list(references)

    mod_path = Path(soke_root) / "mGPT/metrics/sacrebleu.py"
    spec = importlib.util.spec_from_file_location("soke_sacrebleu_ms", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SOKE sacrebleu at {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scores = mod.raw_corpus_bleu(hyp, [ref]).scores
    return {
        "corpus": corpus,
        "clips": len(hypotheses),
        "bleu_level": use_level,
        "bleu1": float(scores[0]),
        "bleu2": float(scores[1]),
        "bleu3": float(scores[2]),
        "bleu4": float(scores[3]),
        "implementation": "SOKE raw_corpus_bleu",
    }


def evaluate_predictions(
    predictions: list[np.ndarray],
    targets: list[np.ndarray] | Any,
    fk: SMPLXJoints,
    *,
    keys: list[str] | None = None,
    fps: float = 25.0,
    fps_list: list[float] | None = None,
    is_uniform_list: list[bool] | None = None,
    expect_neutral_face: bool = False,
    include_neutral_reference_track: bool = True,
    corpus: str | None = None,
    madis_reference_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed official-compatible SOKE/MaDiS/SignNMFlow/SEEL evaluation."""
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("Predictions and targets must be nonempty and have identical length")
    clip_keys = keys if keys is not None else [f"clip_{i}" for i in range(len(predictions))]
    if len(set(clip_keys)) != len(clip_keys):
        raise ValueError("Duplicate clip keys in evaluation")
    if fps_list is not None and len(fps_list) != len(predictions):
        raise ValueError("fps_list length must match predictions length")
    if is_uniform_list is not None and len(is_uniform_list) != len(predictions):
        raise ValueError("is_uniform_list length must match predictions length")
    clip_fps = [float(x) for x in fps_list] if fps_list is not None else [float(fps)] * len(predictions)
    uniform_flags = [bool(x) for x in is_uniform_list] if is_uniform_list is not None else [True] * len(predictions)

    per_clip: dict[str, dict[str, float]] = {}
    neutral_ref_clips: dict[str, dict[str, float]] = {}
    nf_expected = fk.neutral_face.detach().cpu().numpy()

    for key, pred, target, cfps, is_u in zip(clip_keys, predictions, targets, clip_fps, uniform_flags, strict=True):
        pred_arr = np.asarray(pred, dtype=np.float32)
        if (
            pred_arr.ndim != 2
            or pred_arr.shape[1] != POSE_DIM
            or len(pred_arr) == 0
            or not np.isfinite(pred_arr).all()
        ):
            raise ValueError(f"{key}: expected finite nonempty [T,{POSE_DIM}] prediction, got {pred_arr.shape}")
        if expect_neutral_face:
            face_err = float(np.max(np.abs(pred_arr[:, MANUAL_DIM:] - nf_expected[None, :])))
            if face_err > 1e-3:
                raise ValueError(f"{key}: neutral face contract violated (max_abs={face_err:.4e})")

        gen_j = fk(pred_arr)
        ref_j = fk(target)
        row = score_joint_pair(gen_j, ref_j, fps=cfps)
        row["uniform_native_grid"] = float(is_u)
        per_clip[key] = row

        if include_neutral_reference_track:
            ref_n = fk(target, force_neutral_face=True)
            nrow = score_joint_pair(gen_j, ref_n, fps=cfps)
            nrow["uniform_native_grid"] = float(is_u)
            neutral_ref_clips[key] = nrow

    def _aggregate(rows: dict[str, dict[str, float]]) -> dict[str, Any]:
        vals = list(rows.values())
        dyn_vals = [r for r in vals if r.get("uniform_native_grid", 1.0) > 0.5] or vals
        ref_speed = float(np.mean([r["ref_speed"] for r in dyn_vals]))
        ref_accel = float(np.mean([r["ref_accel"] for r in dyn_vals]))
        pred_speed = float(np.mean([r["pred_speed"] for r in dyn_vals]))
        pred_accel = float(np.mean([r["pred_accel"] for r in dyn_vals]))
        ref_lens = np.array([r["reference_frames"] for r in vals], dtype=np.float64)
        signed = np.array([r["duration_signed_err_s"] for r in vals], dtype=np.float64)
        qs = np.quantile(ref_lens, [0.25, 0.50, 0.75])
        quartile_bias = []
        bins = [
            ref_lens <= qs[0],
            (ref_lens > qs[0]) & (ref_lens <= qs[1]),
            (ref_lens > qs[1]) & (ref_lens <= qs[2]),
            ref_lens > qs[2],
        ]
        for bmask in bins:
            quartile_bias.append(float(signed[bmask].mean()) if bmask.any() else 0.0)

        return {
            "clips": len(vals),
            "dynamics_uniform_clips": len([r for r in vals if r.get("uniform_native_grid", 1.0) > 0.5]),
            "soke_dtw_jpe_body": float(np.mean([r["soke_dtw_jpe_body"] for r in vals])),
            "soke_dtw_jpe_hand": float(np.mean([r["soke_dtw_jpe_hand"] for r in vals])),
            "soke_dtw_jpe_all": float(np.mean([r["soke_dtw_jpe_all"] for r in vals])),
            "soke_dtw_pa_jpe_body_ua": float(np.mean([r["soke_dtw_pa_jpe_body_ua"] for r in vals])),
            "soke_dtw_pa_jpe_body_full": float(np.mean([r["soke_dtw_pa_jpe_body_full"] for r in vals])),
            "soke_dtw_pa_jpe_hand": float(np.mean([r["soke_dtw_pa_jpe_hand"] for r in vals])),
            "soke_dtw_pa_jpe_all": float(np.mean([r["soke_dtw_pa_jpe_all"] for r in vals])),
            "soke_dtw_pa_jpe_avg_full": float(np.mean([r["soke_dtw_pa_jpe_avg_full"] for r in vals])),
            "soke_dtw_pa_jpe_avg_ua": float(np.mean([r["soke_dtw_pa_jpe_avg_ua"] for r in vals])),
            "dtw_jpe_body_per_step": float(np.mean([r["dtw_jpe_body_per_step"] for r in vals])),
            "dtw_jpe_hand_per_step": float(np.mean([r["dtw_jpe_hand_per_step"] for r in vals])),
            "dtw_pathlen_all": float(np.mean([r["dtw_pathlen_all"] for r in vals])),
            "dtw_pathlen_body": float(np.mean([r["dtw_pathlen_body"] for r in vals])),
            "dtw_pathlen_hand": float(np.mean([r["dtw_pathlen_hand"] for r in vals])),
            "speed_ratio": float(pred_speed / max(ref_speed, 1e-8)),
            "accel_ratio": float(pred_accel / max(ref_accel, 1e-8)),
            "pred_static_fraction": float(np.mean([r["pred_static_fraction"] for r in dyn_vals])),
            "ref_static_fraction": float(np.mean([r["ref_static_fraction"] for r in dyn_vals])),
            "wrist_rel_mm": float(np.mean([r["wrist_rel_mm"] for r in vals])),
            "bimanual_mae_mm": float(np.mean([r["bimanual_mae_mm"] for r in vals])),
            "duration_mae_seconds": float(np.mean([r["duration_abs_err_s"] for r in vals])),
            "duration_bias_seconds": float(np.mean(signed)),
            "duration_quartile_bias_seconds": quartile_bias,
            "bt_bleu_soke": None,
            "bt_bleu_internal": None,
            "bt_status": "unavailable_unverified_checkpoint",
        }

    summary = _aggregate(per_clip)
    inferred_corpus = corpus or (clip_keys[0].split("/", 1)[0] if "/" in clip_keys[0] else "phoenix")
    result: dict[str, Any] = {
        "metrics": summary,
        "benchmarks": benchmark_protocol_summary(
            summary, corpus=inferred_corpus, madis_metrics=madis_reference_metrics
        ),
        "per_clip": per_clip,
    }
    if include_neutral_reference_track:
        result["neutral_reference_metrics"] = _aggregate(neutral_ref_clips)
    if madis_reference_metrics is not None:
        result["madis_reference_metrics"] = madis_reference_metrics
    return result


# --------------------------------------------------------------------------- Shuffled caption test
def shuffled_captions(items: list[dict], lengths: list[int], seed: int
                      ) -> tuple[list[dict], float]:
    """Derange captions within the same (language, length_bin) while preserving names/noise keys."""
    if len(items) != len(lengths):
        raise ValueError("items and lengths must have equal length")
    groups: dict[tuple[str, int], list[int]] = {}
    for idx, (item, n) in enumerate(zip(items, lengths)):
        lang = str(item.get("lang") or item.get("src") or "de_DGS")
        lbin = int(n) // 32
        groups.setdefault((lang, lbin), []).append(idx)

    # Merge singleton bins into nearest bin of same language so derangement coverage >= 80%.
    by_lang: dict[str, list[tuple[int, list[int]]]] = {}
    for (lang, lbin), idxs in sorted(groups.items()):
        by_lang.setdefault(lang, []).append((lbin, idxs))
    merged_groups: list[list[int]] = []
    for lang, pairs in by_lang.items():
        buf: list[int] = []
        for _, idxs in pairs:
            if len(idxs) >= 2:
                merged_groups.append(idxs)
            else:
                buf.extend(idxs)
        if buf:
            if len(buf) >= 2:
                merged_groups.append(buf)
            elif merged_groups:
                merged_groups[-1].extend(buf)
            else:
                merged_groups.append(buf)

    out = [dict(it) for it in items]
    rng = rng_for(seed, "shuffled_captions")
    changed = 0
    for idxs in merged_groups:
        if len(idxs) < 2:
            continue
        perm = np.asarray(idxs, dtype=int)
        for _ in range(32):
            cand = rng.permutation(perm)
            if not np.any(cand == perm):
                perm = cand
                break
        else:
            perm = np.roll(perm, 1)
        for dst, src in zip(idxs, perm.tolist()):
            out[dst]["text"] = items[src]["text"]
            if out[dst]["text"] != items[dst]["text"]:
                changed += 1
    return out, float(changed / max(1, len(items)))


# --------------------------------------------------------------------------- Upstream SOKE parity
def _selected_functions(path: Path, names: tuple[str, ...], scope: dict) -> dict:
    source = ast.parse(path.read_text(encoding="utf-8"))
    subset = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in subset} != set(names):
        raise ValueError(f"Pinned SOKE function(s) {names} missing in {path}")
    exec(compile(ast.Module(body=subset, type_ignores=[]), str(path), "exec"), scope)
    return scope


def upstream_soke_cost_fns(soke_root: Path) -> dict:
    from math import isinf

    folder = Path(soke_root) / "mGPT"
    scope: dict[str, Any] = {"np": np, "isinf": isinf}
    for name in ("array", "zeros", "full", "argmin", "inf", "ndim"):
        scope[name] = getattr(np, name)
    _selected_functions(folder / "utils/human_models.py", ("rigid_transform_3D", "rigid_align"), scope)
    _selected_functions(folder / "metrics/dtw.py", ("dtw", "_traceback", "l2_dist_align"), scope)
    return scope


def compare_pair_against_upstream(p_tuple, q_tuple, scope: dict,
                                  tol: float = 1e-5) -> dict[str, float]:
    """Compare all 3 regions & both PA conventions directly against upstream SOKE (FP64)."""
    p = [x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else np.asarray(x, dtype=np.float64) for x in p_tuple]
    q = [x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else np.asarray(x, dtype=np.float64) for x in q_tuple]

    def call(i, wanted, align_idx):
        fn = partial(scope["l2_dist_align"], wanted=wanted, align_idx=align_idx)
        return float(scope["dtw"](p[i], q[i], fn)[0])

    upstream = {
        "soke_dtw_jpe_body": call(0, UPPER_BODY_IDX, 0),
        "soke_dtw_jpe_hand": 0.5 * (call(1, None, 0) + call(2, None, 0)),
        "soke_dtw_pa_jpe_body_full": call(0, UPPER_BODY_IDX, None),
        "soke_dtw_pa_jpe_hand": 0.5 * (call(1, None, None) + call(2, None, None)),
        "soke_dtw_pa_jpe_body_ua": float(
            scope["dtw"](p[0][:, UPPER_BODY_IDX], q[0][:, UPPER_BODY_IDX], scope["l2_dist_align"])[0]
        ),
    }
    ours = score_joint_pair(p, q)
    diffs = {k: float(abs(ours[k] - v)) for k, v in upstream.items()}
    if max(diffs.values()) > tol:
        raise AssertionError(f"SOKE upstream parity failed (tol={tol}): {diffs}")
    return diffs


def verify_soke_parity(
    soke_root: str | Path,
    stats_dir: str | Path,
    smplx_dir: str | Path,
    device: str = "cpu",
    real_clips: list[np.ndarray] | None = None,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Run complete SOKE DTW + Procrustes + rot6d/hand_mean FK round-trip parity verification."""
    scope = upstream_soke_cost_fns(Path(soke_root))
    rng = np.random.default_rng(17)
    synth = tuple(rng.normal(size=(7, n, 3)) for n in (144, 21, 21))
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    rigid = tuple(np.repeat((x @ rot) * 1.4 + 3.0, 2, axis=0) for x in synth)

    report: dict[str, Any] = {
        "synthetic_identity": compare_pair_against_upstream(synth, synth, scope, tol=tol),
        "synthetic_rigid_scale_dup": compare_pair_against_upstream(synth, rigid, scope, tol=tol),
    }

    if real_clips:
        fk = SMPLXJoints(smplx_dir, stats_dir, device)
        skel = SkeletonFK(smplx_dir, stats_dir).to(device).eval()
        mean, std = load_stats(stats_dir)
        mean_t = torch.from_numpy(mean).to(device)
        std_t = torch.from_numpy(std).to(device)
        hand_mean = skel.hand_mean[:40].to(device)

        tracks = []
        fk_diffs = []
        for idx, clip in enumerate(real_clips):
            sub = np.asarray(clip, dtype=np.float32)
            sel = np.linspace(0, len(sub) - 1, min(7, len(sub)), dtype=int)
            sub = sub[sel]
            # Neutralize raw face and check rot6d + hand_mean round-trip -> FK parity.
            raw = sub * (std + 1e-10) + mean
            raw[:, MANUAL_DIM:] = 0.0
            norm_neutral = (raw - mean) / (std + 1e-10)

            aa = torch.from_numpy(raw[:, :MANUAL_DIM]).to(device).reshape(-1, 40, 3) + hand_mean
            rot6 = so3.matrix_to_6d(so3.aa_to_matrix(aa))
            aa_rt = so3.matrix_to_aa(so3.rotation_6d_to_matrix(rot6)) - hand_mean
            raw_rt = torch.cat(
                [aa_rt.flatten(-2), torch.zeros(len(sub), 13, device=device)], dim=-1
            )
            norm_rt = ((raw_rt - mean_t) / (std_t + 1e-10)).cpu().numpy()

            t_orig = fk(norm_neutral)
            t_rt = fk(norm_rt)
            max_fk = max(
                float((a - b).abs().max().item()) for a, b in zip(t_orig, t_rt, strict=True)
            )
            if max_fk > tol:
                raise AssertionError(f"rot6d/hand_mean FK round-trip failed: max_fk={max_fk}")
            fk_diffs.append(max_fk)

            rev = tuple(x.flip(0) for x in t_orig)
            report[f"real_clip_{idx}_reversed"] = compare_pair_against_upstream(
                t_orig, rev, scope, tol=tol
            )
            tracks.append(t_orig)

        report["max_fk_roundtrip_m"] = float(max(fk_diffs))
        if len(tracks) >= 2:
            report["real_cross_clip"] = compare_pair_against_upstream(
                tracks[0], tracks[1], scope, tol=tol
            )

    all_dtw = [
        v for k, d in report.items() if isinstance(d, dict) for v in d.values()
    ]
    report["max_dtw_abs_err"] = float(max(all_dtw)) if all_dtw else 0.0
    report["passed"] = True
    return report
