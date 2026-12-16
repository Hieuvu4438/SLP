"""Tests for differentiable SMPL-X FK parity and geometric reconstruction losses."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from methods.motion_alignment.data.pose import load_soke_stats_tensors, make_length_mask
from methods.motion_alignment.geometry import (
    LWRIST_JOINT_IDX,
    CodecReconstructionLoss,
    DifferentiableSMPLXFK,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import SMPLXJoints, smplx_dir


def _has_smplx() -> bool:
    d = smplx_dir()
    return (d / "smplx" / "SMPLX_NEUTRAL.npz").is_file() or (d / "smplx" / "SMPLX_NEUTRAL.pkl").is_file()


@pytest.mark.skipif(not _has_smplx(), reason="SMPL-X model files not available")
def test_differentiable_fk_matches_evaluator_on_all_three_corpora():
    eval_fk = SMPLXJoints("cpu")
    diff_fk = DifferentiableSMPLXFK()
    assert all(not p.requires_grad for p in diff_fk.parameters())

    for cfg_name in ("phoenix_smplx", "csl_smplx", "how2sign_smplx_soke"):
        cfg_path = Path("configs/data") / f"{cfg_name}.yaml"
        if not cfg_path.exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        if not Path(cfg["data"]["root"]).exists():
            continue
        sp = load_sign_smplx_split(cfg, "train")
        clip = sp.targets[0][:24]  # [24, 133] normalized

        ej, el, er = eval_fk(clip, chunk=16, normalised=True)
        dj, dl, dr = diff_fk(torch.from_numpy(clip), chunk=16, normalised=True)
        sj, sl, sr = diff_fk.forward_sparse(torch.from_numpy(clip), chunk=16, normalised=True)

        assert (ej - dj).abs().max().item() < 1e-5, f"{cfg_name} joints parity failed"
        assert (el - dl).abs().max().item() < 1e-5, f"{cfg_name} lhand parity failed"
        assert (er - dr).abs().max().item() < 1e-5, f"{cfg_name} rhand parity failed"
        assert (ej[:, :76] - sj).abs().max().item() < 1e-5, f"{cfg_name} sparse joints parity failed"
        assert (el - sl).abs().max().item() < 1e-5, f"{cfg_name} sparse lhand parity failed"
        assert (er - sr).abs().max().item() < 1e-5, f"{cfg_name} sparse rhand parity failed"


@pytest.mark.skipif(not _has_smplx(), reason="SMPL-X model files not available")
def test_geometry_losses_zero_at_gt_and_gradients_nonzero_and_padding_invariant():
    mean, std = load_soke_stats_tensors()
    diff_fk = DifferentiableSMPLXFK()
    crit = CodecReconstructionLoss(mean, std, fk=diff_fk, fk_frames_per_clip=8, fk_chunk=8)

    torch.manual_seed(3)
    target = 0.2 * torch.randn(2, 12, 133)
    mask = make_length_mask(torch.tensor([8, 12]), max_len=12)

    # 1. GT vs GT == 0 across all components
    out_gt = crit(target, target, mask, all_fk_frames=True)
    for key, val in out_gt.items():
        assert torch.isfinite(val), f"Non-finite {key}"
        assert val.item() < 1e-6, f"Expected 0 at GT for {key}, got {val.item()}"

    # 2. Perturbed prediction -> positive loss and non-zero finite gradient on valid frames only
    pred = (target + 0.1 * torch.randn_like(target)).detach().requires_grad_(True)
    out = crit(pred, target, mask, all_fk_frames=True)
    assert out["loss"].item() > 0.0
    assert out["l_body"].item() > 0.0
    assert out["l_hand"].item() > 0.0
    assert out["l_wrist"].item() > 0.0
    assert out["l_palm"].item() > 0.0
    assert out["l_rot"].item() > 0.0
    out["loss"].backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[0, :8].abs().sum().item() > 0.0
    # Padded frames of clip 0 must receive exact zero gradient
    assert pred.grad[0, 8:].abs().max().item() == 0.0
    # SMPL-X parameters remain untouched
    assert all(p.grad is None for p in diff_fk.parameters())

    # 3. Changing padded frames does not affect loss
    pred2 = pred.detach().clone()
    target2 = target.clone()
    pred2[0, 8:] = 999.0
    target2[0, 8:] = -999.0
    out2 = crit(pred2, target2, mask, all_fk_frames=True)
    assert abs(out2["loss"].item() - out["loss"].item()) < 1e-6


def test_hand_translation_invariance_vs_wrist_relations_and_degenerate_palm():
    mean = torch.zeros(133)
    std = torch.ones(133)
    crit = CodecReconstructionLoss(mean, std, fk=None)

    torch.manual_seed(5)
    gt_j = torch.randn(6, 144, 3) * 0.2
    gt_lh = torch.randn(6, 21, 3) * 0.05
    gt_rh = torch.randn(6, 21, 3) * 0.05
    # Ensure non-degenerate palm triangles
    gt_lh[:, 0] = 0.0
    gt_lh[:, 5] = torch.tensor([0.1, 0.0, 0.0])
    gt_lh[:, 17] = torch.tensor([0.0, 0.1, 0.0])
    gt_rh[:, 0] = 0.0
    gt_rh[:, 5] = torch.tensor([0.1, 0.0, 0.0])
    gt_rh[:, 17] = torch.tensor([0.0, 0.1, 0.0])

    # Translate entire left hand + left wrist joint by +0.25 m along X
    shift = torch.tensor([0.25, 0.0, 0.0])
    pred_j = gt_j.clone()
    pred_j[:, LWRIST_JOINT_IDX] += shift
    pred_lh = gt_lh + shift
    pred_rh = gt_rh.clone()

    fk_out = crit.compute_fk_losses_from_joints(
        pred_j, pred_lh, pred_rh, gt_j, gt_lh, gt_rh, clip_counts=[3, 3]
    )
    assert fk_out["l_hand"].item() < 1e-6, "Local hand loss must be invariant to rigid hand translation"
    assert fk_out["l_palm"].item() < 1e-6, "Palm normal loss must be invariant to translation"
    assert fk_out["l_wrist"].item() > 0.1, "Wrist relation loss L_C must detect global wrist shift"

    # Degenerate GT palm normal (< 1e-6 m^2) must be skipped cleanly without NaN
    deg_lh = gt_lh.clone()
    deg_lh[:, 5] = deg_lh[:, 0]  # zero cross product
    deg_rh = gt_rh.clone()
    deg_rh[:, 17] = deg_rh[:, 0]
    fk_deg = crit.compute_fk_losses_from_joints(
        gt_j, deg_lh, deg_rh, gt_j, deg_lh, deg_rh, clip_counts=[3, 3]
    )
    assert torch.isfinite(fk_deg["l_palm"])
    assert fk_deg["l_palm"].item() == 0.0
