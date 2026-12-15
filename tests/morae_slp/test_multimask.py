"""Tests for Direction 1 (R1) time-varying multi-masking (J-C_h-W) on MoRAE V3 Sign-JEPA."""

from __future__ import annotations

import logging

import pytest
import torch

from methods.morae_slp.core.autoencoder import LatentSpace
from methods.morae_slp.core.data import EXPR_GROUP, JAW_GROUP, POSE_DIM
from methods.morae_slp.core.stages import load_jepa, space_spec
from methods.morae_slp.multimask.jepa import MultiMaskSignJEPA, velocity_closure
from methods.morae_slp.multimask.policies import (ARM_CHAINS, BODY_IDX, LHAND_IDX, MultiMaskPolicy,
                                                  RHAND_IDX, resolve_policy, sample_clip_mask)
from methods.morae_slp.multimask.train import run_ae_stage, train_multimask_jepa
from slp.data import Split
from slp.tracking.run import RunContext


def _tiny_hp():
    return {
        "device": "cpu",
        "precision": "fp32",
        "workers": 0,
        "latent": {"kind": "jepa", "dim": 8, "min_std": 0.01, "recalibrate": True},
        "jepa": {
            "width": 16, "depth": 2, "heads": 2, "pred_width": 8, "pred_depth": 1, "pred_heads": 2,
            "mlp_ratio": 2.0, "input_velocity": True, "feature_layers": 2, "momentum": 0.99,
            "crop_min": 12, "crop_max": 24, "batch_size": 4, "microbatch": 2, "updates": 2,
            "warmup_updates": 1, "eval_every": 1, "lr": 1e-3, "min_lr_ratio": 0.1,
            "betas": [0.9, 0.95], "weight_decay": 0.01, "grad_clip": 1.0,
        },
        "ae": {
            "compressor": {"attn_width": 32, "heads": 4, "rope": True},
            "decoder": {"width": 16, "depth": 1, "heads": 2},
            "kl_weight": 1e-4, "part_weights": [1, 1, 1, 1], "velocity_weight": 0.0,
            "fk_weight": 0.0, "fk_frames": 4, "crop_min": 12, "crop_max": 24,
            "batch_size": 4, "microbatch": 2, "updates": 2, "warmup_updates": 1,
            "eval_every": 1, "lr": 1e-3, "min_lr_ratio": 0.1,
            "betas": [0.9, 0.95], "weight_decay": 0.01, "grad_clip": 1.0,
        },
    }


def _tiny_split(n: int = 8) -> Split:
    gen = torch.Generator().manual_seed(7)
    inputs = [{"name": f"clip_{i}", "src": "phoenix", "lang": "de_DGS", "text": f"sign {i}"}
              for i in range(n)]
    targets = [torch.randn(16 + (i % 5) * 2, POSE_DIM, generator=gen).numpy() for i in range(n)]
    return Split(inputs=inputs, targets=targets)


def test_policy_resolution_and_geometry_contracts():
    jcw = resolve_policy("J-C_h-W")
    assert set(jcw) == {"J", "C_h", "W"}
    assert sum(jcw.values()) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        resolve_policy("J-UNKNOWN")

    # J: whole trajectory, 8-12 manual joints stratified across body / LH / RH
    for i in range(20):
        draw = sample_clip_mask(40, {"J": 100.0}, key=(0, i, "J"))
        assert not draw.fallback
        assert (draw.hidden == draw.hidden[:1]).all()
        joints = draw.hidden[0]
        assert 8 <= int(joints.sum()) <= 12
        assert 2 <= int(joints[BODY_IDX].sum()) <= 3
        assert 3 <= int(joints[LHAND_IDX].sum()) <= 5
        assert 3 <= int(joints[RHAND_IDX].sum()) <= 5

    # C_h: exactly one hand's 15 finger joints, wrist stays visible, 2-sided hand anchors
    for i in range(20):
        draw = sample_clip_mask(40, {"C_h": 100.0}, key=(0, i, "C_h"))
        assert not draw.fallback
        assert not draw.hidden[:, BODY_IDX].any()
        lh_any = draw.hidden[:, LHAND_IDX].any()
        rh_any = draw.hidden[:, RHAND_IDX].any()
        assert lh_any ^ rh_any
        hand = LHAND_IDX if lh_any else RHAND_IDX
        rows = draw.hidden[:, hand].all(axis=-1)
        idx = rows.nonzero()[0]
        assert idx[0] >= 1 and idx[-1] <= 38  # both sides visible

    # W: nested arm chain of one side, fingers untouched, arm temporal anchor outside gap
    valid_chains = {tuple(sorted(ARM_CHAINS[s][-d:])) for s in (0, 1) for d in (1, 2, 3)}
    for i in range(20):
        draw = sample_clip_mask(40, {"W": 100.0}, key=(0, i, "W"))
        assert not draw.fallback
        assert not draw.hidden[:, LHAND_IDX].any()
        assert not draw.hidden[:, RHAND_IDX].any()
        hidden_joints = tuple(sorted(draw.hidden.any(axis=0).nonzero()[0].tolist()))
        assert hidden_joints in valid_chains
        assert (~draw.hidden)[:, list(hidden_joints)].any()

    # Batch mask never hides face groups (40, 41) or padded frames (t >= length)
    policy = MultiMaskPolicy("J-C_h-W")
    lengths = torch.tensor([24, 36, 18, 40])
    mask, stats = policy.sample_batch(lengths, seed=17, draw_index=0, max_len=44)
    assert mask.shape == (4, 44, 42)
    assert not mask[:, :, JAW_GROUP].any()
    assert not mask[:, :, EXPR_GROUP].any()
    for b, n in enumerate(lengths.tolist()):
        assert not mask[b, n:].any()
        assert mask[b, :n, :40].any()
    assert 0.0 < stats["mask_ratio"] < 0.8


def test_velocity_closure_and_zero_hidden_pose_leakage():
    model = MultiMaskSignJEPA(width=16, depth=2, heads=2, pred_width=8, pred_depth=1,
                              pred_heads=2, mlp_ratio=2.0, input_velocity=True, feature_layers=2)
    model.eval()
    lengths = torch.tensor([20, 28])
    poses = torch.randn(2, 30, POSE_DIM)

    # Explicit single-frame hidden joint test: hiding group g at t=7 must mask v[7,g] and v[8,g]
    gm = torch.zeros(2, 30, 42, dtype=torch.bool)
    gm[0, 7, 10] = True
    valid = torch.arange(30)[None, :] < lengths[:, None]
    vel_gm = velocity_closure(gm, valid)
    assert vel_gm[0, 7, 10] and vel_gm[0, 8, 10]
    assert not vel_gm[0, 6, 10] and not vel_gm[0, 9, 10]

    # Full J-C_h-W hidden-value intervention test: mutating hidden poses must NOT affect
    # masked inputs (pose or velocity) OR online encoder representations!
    policy = MultiMaskPolicy("J-C_h-W")
    mask, _ = policy.sample_batch(lengths, seed=42, draw_index=3, max_len=30)
    poses_mut = poses.clone()
    pose_cm = (mask.float() @ model.members[:, :POSE_DIM].float()) > 0
    poses_mut[pose_cm] += 1234.5

    u_clean = model.masked_inputs(model.inputs(poses, lengths), mask, valid)
    u_mut = model.masked_inputs(model.inputs(poses_mut, lengths), mask, valid)
    assert torch.equal(u_clean, u_mut)

    with torch.no_grad():
        h_clean, _ = model.online(u_clean, valid)
        h_mut, _ = model.online(u_mut, valid)
    assert torch.equal(h_clean, h_mut)

    # Padding invariance: mutating padded frames t >= length must not affect loss or outputs.
    poses_pad = poses.clone()
    poses_pad[0, 20:] = 999.0
    poses_pad[1, 28:] = -999.0
    loss_a = model.loss(poses, lengths, mask)["loss"]
    loss_b = model.loss(poses_pad, lengths, mask)["loss"]
    assert torch.allclose(loss_a, loss_b, atol=0, rtol=0)


def test_multimask_jepa_resume_and_v3_stage2_compatibility(tmp_path):
    hp = _tiny_hp()
    train_split, val_split = _tiny_split(8), _tiny_split(4)
    policy = MultiMaskPolicy("J-C_h-W")
    logger = logging.getLogger("test_multimask")
    device = torch.device("cpu")

    # Stage 1: simulate a real mid-stage interruption at step 1 -> resume to step 2 -> jepa.pt
    jepa_dir = tmp_path / "jepa"
    jepa_dir.mkdir()
    resume = jepa_dir / "jepa_resume.pt"
    jepa_path = jepa_dir / "jepa.pt"
    hp_step1 = {**hp, "jepa": {**hp["jepa"], "updates": 1}}
    model1, arch1 = train_multimask_jepa(train_split, val_split, hp_step1, policy, device, "fp32",
                                         RunContext(jepa_dir, 0, logger), jepa_path,
                                         resume_path=resume, resume_every=1)
    assert jepa_path.is_file() and not resume.is_file()

    # Construct a step-1 resume checkpoint and verify resuming to step 2 completes cleanly
    from methods.morae_slp.core.training import make_optimizer

    jepa_path.unlink()
    opt = make_optimizer([*model1.online.parameters(), *model1.predictor.parameters(), model1.mask_value],
                         hp["jepa"])
    torch.save({
        "version": 1, "arch": arch1, "policy_sha256": policy.sha256, "policy": policy.name,
        "step": 1, "elapsed_seconds": 0.1, "model": model1.state_dict(), "optimizer": opt.state_dict(),
    }, resume)
    model, arch = train_multimask_jepa(train_split, val_split, hp, policy, device, "fp32",
                                       RunContext(jepa_dir, 0, logger), jepa_path,
                                       resume_path=resume, resume_every=1)
    assert jepa_path.is_file() and not resume.is_file()

    # Standard MoRAE V3 loader (`load_jepa`) and Stage 2 AE (`run_ae_stage`) load it seamlessly
    loaded, loaded_arch = load_jepa(jepa_path, device)
    assert loaded_arch == arch
    spec = space_spec(hp, loaded_arch)
    space = LatentSpace(**spec)
    space.load_teacher(loaded)

    ae_dir = tmp_path / "ae"
    ae_dir.mkdir()
    ae_path = ae_dir / "ae.pt"
    run_ae_stage(jepa_path, ae_path, train_split, val_split, hp, "", device, "fp32",
                 RunContext(ae_dir, 0, logger), ["phoenix_smplx"], policy, None, None)
    assert ae_path.is_file()
    ckpt = torch.load(ae_path, map_location="cpu", weights_only=True)
    assert "calibration" in ckpt
    assert ckpt["multimask"]["policy"] == "J-C_h-W"
