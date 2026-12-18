"""Principled Anti-Regression-to-Mean objectives, Mid-Step CFG, and Realism Audit for Method 7 (UniPropFlow).

Addresses the Perception-Distortion / Regression-to-Mean collapse in continuous 3D Sign Language Production:
  1. 3D Kinematic Envelope & Hold-Stroke Preservation (`kinematic_envelope_loss`):
     Prevents spatial amplitude compression (e.g., 68% chest-shrunk signing) and finger-flexion
     blurring ("mitten hands") via asymmetric log-ratio matching of per-clip 3D temporal dispersion,
     90th-percentile peak excursions, and multi-scale (dt=1, dt=3) Move-Hold stroke energy across
     body workspace, wrist-to-body relations, and SO(3)-invariant canonical palm-frame handshapes.
  2. Strictly Proper 3D Energy-Score Soft-DTW Repulsion (`energy_score_repulsion_loss`):
     Pairs M=2 independent rollouts x^(1), x^(2) ~ P_theta(.|c) with a low-pass filtered,
     GT-scale-capped 3D trajectory diversity bonus -0.5 * beta * d_3D(x^(1), x^(2)), breaking
     the MSE/Soft-DTW theorem that forces Phi(z_0, c) -> E[y|c] independent of z_0.
  3. On-Manifold Limited-Interval CFG (`sample_rollout_cfg`):
     Guides intermediate flow steps away from the unconditional generic-mean trajectory toward
     text-specific distinctive signing while projecting the final step cleanly onto the frozen
     SMPL-X 3D manifold with closed-loop 3D proprioceptive feedback.
  4. Anti-Gaming Realism Audit (`compute_realism_audit`):
     Quantifies amplitude, peak excursion, canonical handshape articulation variance, and stochastic
     draw diversity alongside official SOKE + SiCLIP metrics so no model can hide mean-collapse.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..articulated_bridge_field.soft_dtw import extract_articulated_3d_state, hand_canonical_frame
from ..kineflow_llm.kinematic_flow import ArticulatedKinematicFlowHead, extract_proprioceptive_3d


def _masked_temporal_std(x: Tensor, mask: Tensor, eps: float = 1e-4) -> Tensor:
    """Compute per-clip RMS temporal 3D dispersion [B] over valid frames of x [B, S, J, 3]."""
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)  # [B]
    mean = (x * mf[:, :, None, None]).sum(dim=1, keepdim=True) / denom[:, None, None, None]
    sq = ((x - mean).square().sum(dim=-1)).mean(dim=-1)  # [B, S] mean squared 3D radius per joint
    var = (sq * mf).sum(dim=1) / denom  # [B]
    return (var + eps * eps).sqrt()


def _masked_peak90(x: Tensor, mask: Tensor, eps: float = 1e-4) -> Tensor:
    """Compute per-clip 90th-percentile 3D excursion radius from clip mean [B] for x [B, S, J, 3]."""
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)
    mean = (x * mf[:, :, None, None]).sum(dim=1, keepdim=True) / denom[:, None, None, None]
    # Per-frame RMS distance from clip mean across joints: [B, S]
    rad = ((x - mean).square().sum(dim=-1).mean(dim=-1) + eps * eps).sqrt()
    peaks = []
    for i in range(x.shape[0]):
        n = int(m[i].sum().item())
        if n <= 1:
            peaks.append(rad[i, 0])
        else:
            peaks.append(torch.quantile(rad[i, :n], 0.90))
    return torch.stack(peaks, dim=0)


def _masked_stroke_energy(x: Tensor, mask: Tensor, lag: int = 1, eps: float = 1e-4) -> Tensor:
    """Per-clip RMS multi-scale temporal displacement energy ||x_{t+lag} - x_t||_2 [B]."""
    if x.shape[1] <= lag:
        return x.new_full((x.shape[0],), eps)
    m = mask.to(torch.bool)
    pm = (m[:, lag:] & m[:, :-lag]).float()
    denom = pm.sum(dim=1).clamp_min(1.0)
    dx_sq = (x[:, lag:] - x[:, :-lag]).square().sum(dim=-1).mean(dim=-1)  # [B, S-lag]
    return ((dx_sq * pm).sum(dim=1) / denom + eps * eps).sqrt()


def _asym_log_ratio_loss(pred_s: Tensor, gt_s: Tensor, *, under_weight: float = 0.60, eps: float = 1e-3) -> Tensor:
    """Symmetric SmoothL1 on log(pred/gt) + extra quadratic penalty on under-dispersion (pred < gt)."""
    log_r = torch.log((pred_s.float() + eps) / (gt_s.float() + eps))
    sym = F.smooth_l1_loss(log_r, torch.zeros_like(log_r), beta=0.15, reduction="mean")
    under = F.relu(-log_r).square().mean()
    return sym + float(under_weight) * under


def kinematic_envelope_loss(
    pred_state: dict[str, Tensor],
    gt_state: dict[str, Tensor],
    mask: Tensor,
    *,
    under_weight: float = 0.60,
) -> dict[str, Tensor]:
    """Differentiable 3D Kinematic Envelope, Canonical Handshape Dispersion, and Hold-Stroke Energy Loss.

    Matches per-clip spatial signing workspace (body + wrist-to-body relations), SO(3)-invariant
    finger articulation dispersion, 90th-percentile peak excursions, and multi-scale (lag=1,3)
    Move-Hold stroke energy so the model cannot game Soft-DTW by shrinking toward the chest mean.
    """
    m = mask.to(torch.bool)

    p_body, g_body = pred_state["body"].float(), gt_state["body"].float()
    p_wrist, g_wrist = pred_state["wrist"].float(), gt_state["wrist"].float()
    p_lhc = hand_canonical_frame(pred_state["lhand"].float())
    p_rhc = hand_canonical_frame(pred_state["rhand"].float())
    g_lhc = hand_canonical_frame(gt_state["lhand"].float())
    g_rhc = hand_canonical_frame(gt_state["rhand"].float())
    p_hc = torch.cat([p_lhc, p_rhc], dim=-2)  # [B, S, 42, 3]
    g_hc = torch.cat([g_lhc, g_rhc], dim=-2)

    # 1. Spatial temporal dispersion (std) per articulator
    l_std_body = _asym_log_ratio_loss(_masked_temporal_std(p_body, m), _masked_temporal_std(g_body, m), under_weight=under_weight)
    l_std_wrist = _asym_log_ratio_loss(_masked_temporal_std(p_wrist, m), _masked_temporal_std(g_wrist, m), under_weight=under_weight)
    l_std_hand = _asym_log_ratio_loss(_masked_temporal_std(p_hc, m), _masked_temporal_std(g_hc, m), under_weight=under_weight)
    loss_std = 0.30 * l_std_body + 0.35 * l_std_wrist + 0.35 * l_std_hand

    # 2. 90th-percentile peak excursion (prevents damped peaks!)
    l_pk_body = _asym_log_ratio_loss(_masked_peak90(p_body, m), _masked_peak90(g_body, m), under_weight=under_weight)
    l_pk_wrist = _asym_log_ratio_loss(_masked_peak90(p_wrist, m), _masked_peak90(g_wrist, m), under_weight=under_weight)
    l_pk_hand = _asym_log_ratio_loss(_masked_peak90(p_hc, m), _masked_peak90(g_hc, m), under_weight=under_weight)
    loss_peak = 0.30 * l_pk_body + 0.40 * l_pk_wrist + 0.30 * l_pk_hand

    # 3. Multi-scale Move-Hold stroke energy (lag=1 sharp strokes + lag=3 phrase sweeps)
    l_st1_w = _asym_log_ratio_loss(_masked_stroke_energy(p_wrist, m, lag=1), _masked_stroke_energy(g_wrist, m, lag=1), under_weight=under_weight)
    l_st3_w = _asym_log_ratio_loss(_masked_stroke_energy(p_wrist, m, lag=3), _masked_stroke_energy(g_wrist, m, lag=3), under_weight=under_weight)
    l_st1_h = _asym_log_ratio_loss(_masked_stroke_energy(p_hc, m, lag=1), _masked_stroke_energy(g_hc, m, lag=1), under_weight=under_weight)
    l_st3_h = _asym_log_ratio_loss(_masked_stroke_energy(p_hc, m, lag=3), _masked_stroke_energy(g_hc, m, lag=3), under_weight=under_weight)
    loss_stroke = 0.25 * (l_st1_w + l_st3_w + l_st1_h + l_st3_h)

    total = 0.45 * loss_std + 0.35 * loss_peak + 0.20 * loss_stroke
    with torch.no_grad():
        amp_w = (_masked_temporal_std(p_wrist, m) / _masked_temporal_std(g_wrist, m).clamp_min(1e-3)).mean()
        amp_h = (_masked_temporal_std(p_hc, m) / _masked_temporal_std(g_hc, m).clamp_min(1e-3)).mean()
    return {
        "total": total,
        "std": loss_std,
        "peak": loss_peak,
        "stroke": loss_stroke,
        "amp_wrist_ratio": amp_w,
        "amp_hand_ratio": amp_h,
    }


def _lowpass_3d(x: Tensor, mask: Tensor) -> Tensor:
    """Apply normalized 3-tap [0.25, 0.5, 0.25] temporal low-pass filter so repulsion ignores frame jitter."""
    bsz, sl = x.shape[:2]
    if sl <= 2:
        return x
    mf = mask.float()[:, :, None]  # [B, S, 1]
    flat = x.reshape(bsz, sl, -1) * mf
    # Pad edges by replication via conv1d
    pad_x = F.pad(flat.transpose(1, 2), (1, 1), mode="replicate")
    pad_m = F.pad(mf.transpose(1, 2), (1, 1), mode="replicate")
    k = x.new_tensor([0.25, 0.50, 0.25]).view(1, 1, 3)
    num = F.conv1d(pad_x, k.expand(flat.shape[-1], 1, 3), groups=flat.shape[-1])
    den = F.conv1d(pad_m, k).clamp_min(1e-4)
    return (num / den).transpose(1, 2).reshape_as(x)


def energy_score_repulsion_loss(
    pred_state_a: dict[str, Tensor],
    pred_state_b: dict[str, Tensor],
    gt_state: dict[str, Tensor],
    mask: Tensor,
    *,
    beta: float = 0.22,
    cap_ratio: float = 0.65,
) -> dict[str, Tensor]:
    """Strictly Proper 3D Energy-Score repulsion term for M=2 independent rollouts.

    Computes the low-pass filtered 3D kinematic separation d_3D(x^(1), x^(2)) normalized by
    each clip's ground-truth 3D dispersion sigma_GT, smoothly saturated at `cap_ratio` so
    valid multi-modal variation is rewarded without ever encouraging off-manifold divergence.

    Add `out["loss"]` (which is <= 0) to the average 3D loss of the two paired rollouts!
    """
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)

    def _pair_norm_dist(a: Tensor, b: Tensor, g: Tensor, floor: float) -> Tensor:
        a_lp = _lowpass_3d(a.float(), m)
        b_lp = _lowpass_3d(b.float(), m)
        # RMS 3D distance per frame -> clip mean
        d_frame = ((a_lp - b_lp).square().sum(dim=-1).mean(dim=-1) + 1e-8).sqrt()
        d_clip = (d_frame * mf).sum(dim=1) / denom  # [B]
        sig_gt = _masked_temporal_std(g.float(), m).detach().clamp_min(floor)  # [B]
        return d_clip / sig_gt  # dimensionless O(1)

    d_body = _pair_norm_dist(pred_state_a["body"], pred_state_b["body"], gt_state["body"], 0.015)
    d_wrist = _pair_norm_dist(pred_state_a["wrist"], pred_state_b["wrist"], gt_state["wrist"], 0.020)
    a_hc = torch.cat([hand_canonical_frame(pred_state_a["lhand"].float()), hand_canonical_frame(pred_state_a["rhand"].float())], dim=-2)
    b_hc = torch.cat([hand_canonical_frame(pred_state_b["lhand"].float()), hand_canonical_frame(pred_state_b["rhand"].float())], dim=-2)
    g_hc = torch.cat([hand_canonical_frame(gt_state["lhand"].float()), hand_canonical_frame(gt_state["rhand"].float())], dim=-2)
    d_hand = _pair_norm_dist(a_hc, b_hc, g_hc, 0.008)

    d_norm = 0.30 * d_body + 0.40 * d_wrist + 0.30 * d_hand  # [B]
    cap = float(cap_ratio)
    capped = cap * torch.tanh(d_norm / max(cap, 1e-4))
    loss = -0.5 * float(beta) * capped.mean()
    return {
        "loss": loss,
        "pair_dist_norm": d_norm.mean().detach(),
        "capped_dist": capped.mean().detach(),
    }


def make_null_text(txt: Tensor, tmask: Tensor) -> tuple[Tensor, Tensor]:
    """Create a clean unconditional null-text input (single zero token) for CFG training & inference."""
    null_txt = torch.zeros_like(txt)
    null_mask = torch.zeros_like(tmask, dtype=torch.bool)
    null_mask[:, 0] = True
    return null_txt, null_mask


def sample_rollout_cfg(
    flow_head: ArticulatedKinematicFlowHead,
    z_cond: Tensor,
    mu_cond: Tensor,
    mask: Tensor,
    *,
    z_uncond: Tensor | None = None,
    mu_uncond: Tensor | None = None,
    cfg_scale: float = 1.0,
    cfg_steps: tuple[int, ...] = (0, 1, 2),
    noise: Tensor | None = None,
    steps: int = 4,
    sigma_body: float | None = None,
    sigma_hand: float | None = None,
    vel_scale: float = 1.0,
    codec: torch.nn.Module | None = None,
    scale: torch.nn.Module | None = None,
    fk: torch.nn.Module | None = None,
    use_feedback: bool = True,
    detach_feedback: bool = True,
) -> Tensor:
    """On-Manifold Limited-Interval CFG 4-step rollout with 3D Proprioceptive Geometric Feedback.

    When `cfg_scale == 1.0` or `z_uncond is None`, reduces identically to `flow_head.sample_rollout`.
    When `cfg_scale > 1.0`, applies guidance only on `cfg_steps` (default intermediate steps 0,1,2)
    and keeps the final projection step at `w = 1.0` with 3D feedback so the output never leaves
    the calibrated SMPL-X 3D manifold.
    """
    if float(cfg_scale) == 1.0 or z_uncond is None or mu_uncond is None:
        return flow_head.sample_rollout(
            z_cond,
            mu_cond,
            mask,
            noise=noise,
            steps=steps,
            sigma_body=sigma_body,
            sigma_hand=sigma_hand,
            vel_scale=vel_scale,
            codec=codec,
            scale=scale,
            fk=fk,
            use_feedback=use_feedback,
            detach_feedback=detach_feedback,
        )

    m = mask.to(torch.bool)
    mf = m.float().unsqueeze(-1)
    sb = flow_head.sigma_body if sigma_body is None else float(sigma_body)
    sh = flow_head.sigma_hand if sigma_hand is None else float(sigma_hand)
    if noise is None:
        noise = torch.randn_like(mu_cond)
    sig_vec = mu_cond.new_tensor([sb] * 24 + [sh] * 48 + [sb] * 24)
    y = (mu_cond.float() + noise.float() * sig_vec) * mf

    grid = torch.linspace(0.0, 1.0, int(steps) + 1, device=y.device, dtype=torch.float32)
    bsz = y.shape[0]
    proprio: Tensor | None = None
    active_steps = set(int(s) for s in cfg_steps)
    w = float(cfg_scale)

    for k in range(int(steps)):
        t_cur = grid[k].expand(bsz)
        t_nxt = grid[k + 1]
        dt = t_nxt - grid[k]

        y_c = flow_head.forward(y, t_cur, t_cur, z_cond, mu_cond, m, proprio_3d=proprio, return_rep=False)
        assert isinstance(y_c, Tensor)
        if k in active_steps:
            y_u = flow_head.forward(y, t_cur, t_cur, z_uncond, mu_uncond, m, proprio_3d=proprio, return_rep=False)
            assert isinstance(y_u, Tensor)
            y_hat_1 = (y_u + w * (y_c - y_u)) * mf
        else:
            y_hat_1 = y_c

        if k == int(steps) - 1:
            if vel_scale != 1.0:
                y = (y + float(vel_scale) * (y_hat_1 - y)) * mf
            else:
                y = y_hat_1
        else:
            denom = (1.0 - grid[k]).clamp_min(1e-4)
            v = float(vel_scale) * (y_hat_1 - y) / denom
            y = (y + dt * v) * mf

            if use_feedback and codec is not None and scale is not None and fk is not None:
                prop_src = y_hat_1.detach() if detach_feedback else y_hat_1
                with torch.set_grad_enabled(not detach_feedback):
                    pose_p = codec.decode(scale.inverse(prop_src, m), m).float()
                    pose_s = pose_p[:, 0::2]
                    j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
                    sl = pose_s.shape[1]
                    proprio = extract_proprioceptive_3d(
                        j76.view(bsz, sl, 76, 3),
                        lh21.view(bsz, sl, 21, 3),
                        rh21.view(bsz, sl, 21, 3),
                        m,
                    )
    return y


@torch.no_grad()
def compute_realism_audit(
    preds: list[np.ndarray],
    targets: list[np.ndarray],
    fk: torch.nn.Module,
    *,
    preds_draw2: list[np.ndarray] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Anti-Regression-to-Mean Realism Audit on 3D SMPL-X sequences.

    Reports per-clip ratios (Pred / GT, ideal = 1.00):
      - amp_ratio_body, amp_ratio_wrist, amp_ratio_hand, handshape_var_ratio
      - peak90_ratio_body, peak90_ratio_wrist, peak90_ratio_hand
      - draw_diversity_wrist_cm (when `preds_draw2` is provided; > 0 proves non-collapsed stochasticity)
    """
    dev = torch.device(device) if device is not None else next(fk.parameters()).device

    def _clip_stats(seq: np.ndarray) -> dict[str, float]:
        t = torch.as_tensor(np.asarray(seq, dtype=np.float32), device=dev)
        j76, lh21, rh21 = fk.forward_sparse(t, chunk=1024)
        st = extract_articulated_3d_state(j76.unsqueeze(0), lh21.unsqueeze(0), rh21.unsqueeze(0))
        m = torch.ones(1, len(seq), dtype=torch.bool, device=dev)
        hc = torch.cat([hand_canonical_frame(st["lhand"]), hand_canonical_frame(st["rhand"])], dim=-2)
        hw = torch.cat([st["lhand"], st["rhand"]], dim=-2)
        return {
            "std_body": float(_masked_temporal_std(st["body"], m).item()),
            "std_wrist": float(_masked_temporal_std(st["wrist"], m).item()),
            "std_hand": float(_masked_temporal_std(hw, m).item()),
            "std_hc": float(_masked_temporal_std(hc, m).item()),
            "pk_body": float(_masked_peak90(st["body"], m).item()),
            "pk_wrist": float(_masked_peak90(st["wrist"], m).item()),
            "pk_hand": float(_masked_peak90(hc, m).item()),
            "wrist_traj": st["wrist"][0].cpu().numpy(),
        }

    ratios: dict[str, list[float]] = {
        "amp_ratio_body": [],
        "amp_ratio_wrist": [],
        "amp_ratio_hand": [],
        "handshape_var_ratio": [],
        "peak90_ratio_body": [],
        "peak90_ratio_wrist": [],
        "peak90_ratio_hand": [],
    }
    div_cm: list[float] = []

    for i, (pr, gt) in enumerate(zip(preds, targets, strict=True)):
        sp = _clip_stats(pr)
        sg = _clip_stats(gt)
        ratios["amp_ratio_body"].append(sp["std_body"] / max(sg["std_body"], 1e-4))
        ratios["amp_ratio_wrist"].append(sp["std_wrist"] / max(sg["std_wrist"], 1e-4))
        ratios["amp_ratio_hand"].append(sp["std_hand"] / max(sg["std_hand"], 1e-4))
        ratios["handshape_var_ratio"].append(sp["std_hc"] / max(sg["std_hc"], 1e-4))
        ratios["peak90_ratio_body"].append(sp["pk_body"] / max(sg["pk_body"], 1e-4))
        ratios["peak90_ratio_wrist"].append(sp["pk_wrist"] / max(sg["pk_wrist"], 1e-4))
        ratios["peak90_ratio_hand"].append(sp["pk_hand"] / max(sg["pk_hand"], 1e-4))
        if preds_draw2 is not None:
            sp2 = _clip_stats(preds_draw2[i])
            n_min = min(len(sp["wrist_traj"]), len(sp2["wrist_traj"]))
            d = np.linalg.norm(sp["wrist_traj"][:n_min] - sp2["wrist_traj"][:n_min], axis=-1).mean() * 100.0
            div_cm.append(float(d))

    out = {k: float(np.mean(v)) for k, v in ratios.items()}
    if div_cm:
        out["draw_diversity_wrist_cm"] = float(np.mean(div_cm))
    return out
