"""Critical correctness tests for Sign-JEPA (R0/R0N/R1) and JointTimeJEPA (R2).

Verifies:
1. ZERO velocity endpoint leakage: mutating ANY hidden pose[b, t, c] produces BIT-IDENTICAL
   online masked inputs across ALL frames (including delta[t] and delta[t+1]!), while clean
   teacher representations DO change.
2. Pad invariance: extra padding beyond clip length does not alter valid outputs or loss.
3. Odd clip lengths & all target modes (all_frames, hidden_frames, hidden_frames_aux).
4. Finite gradients on online/predictor/mask_value, frozen teacher, EMA update only on call.
5. JointTimeEncoder pre-projection sanitization (mutating hidden rot6d -> identical outputs).
"""

from __future__ import annotations

import torch

from methods.multimask_signrae.data import N_GROUPS, N_MANUAL_GROUPS, POSE_DIM, valid_frames, with_velocity
from methods.multimask_signrae.jepa import (
    JointTimeJEPA,
    SignJEPA,
    default_manual_graph_distances,
)
from methods.multimask_signrae.masking import MaskPolicy


def _tiny_jepa(**kwargs) -> SignJEPA:
    defaults = dict(
        width=64, depth=2, heads=4, pred_width=32, pred_depth=2, pred_heads=4,
        mlp_ratio=2.0, input_velocity=True, feature_layers=2, manual_only=True,
    )
    defaults.update(kwargs)
    return SignJEPA(**defaults)


def test_velocity_endpoint_leakage_is_strictly_zero():
    torch.manual_seed(0)
    model = _tiny_jepa().eval()
    b, t_max = 3, 45
    lengths = torch.tensor([31, 45, 37])
    poses = torch.randn(b, t_max, POSE_DIM)
    pol = MaskPolicy("C4", manual_only=True)
    gm, _ = pol.sample_batch(lengths, seed=17, draw_index=0, max_len=t_max)

    # Identify hidden pose channels and mutate ONLY those hidden slots by +500.0!
    valid = valid_frames(lengths, t_max)
    pm = (model.normalize_group_mask(gm, t_max, valid).float() @ model.pose_members.float()) > 0
    assert pm.any(), "Test mask must hide at least some slots"

    mutated = poses.clone()
    mutated[pm] += 500.0

    u_clean = with_velocity(poses, lengths)
    u_mut = with_velocity(mutated, lengths)
    # Clean inputs MUST differ (including adjacent delta[t+1]!).
    assert not torch.equal(u_clean, u_mut)

    m_clean = model.masked_inputs(u_clean, gm, lengths)
    m_mut = model.masked_inputs(u_mut, gm, lengths)
    # Online masked inputs MUST be BIT-IDENTICAL across all frames and channels!
    assert torch.equal(m_clean, m_mut), "Velocity endpoint leakage detected in masked_inputs!"

    # Online encoder outputs must also be bit-identical, while teacher outputs MUST change.
    with torch.no_grad():
        h_clean, _ = model.online(m_clean, valid)
        h_mut, _ = model.online(m_mut, valid)
        assert torch.equal(h_clean, h_mut)

        t_clean, _ = model.teacher(u_clean, valid)
        t_mut, _ = model.teacher(u_mut, valid)
        assert not torch.allclose(t_clean[valid], t_mut[valid])


def test_pad_invariance_and_odd_length():
    torch.manual_seed(1)
    model = _tiny_jepa().eval()
    lengths = torch.tensor([23, 35])
    poses_short = torch.randn(2, 35, POSE_DIM)
    poses_padded = torch.cat([poses_short, torch.randn(2, 17, POSE_DIM) * 99.0], dim=1)

    pol = MaskPolicy("C7", manual_only=True)
    gm_short, _ = pol.sample_batch(lengths, seed=7, max_len=35)
    gm_pad = torch.cat([gm_short, torch.zeros(2, 17, N_GROUPS, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        out_s = model.loss(poses_short, lengths, gm_short)
        out_p = model.loss(poses_padded, lengths, gm_pad)
    torch.testing.assert_close(out_s["loss"], out_p["loss"], atol=1e-5, rtol=1e-5)


def test_target_modes_finite_gradients_and_ema_update():
    torch.manual_seed(2)
    lengths = torch.tensor([24, 33])
    poses = torch.randn(2, 33, POSE_DIM)
    gm, _ = MaskPolicy("C4", manual_only=True).sample_batch(lengths, seed=11, max_len=33)

    for mode in ("all_frames", "hidden_frames", "hidden_frames_aux"):
        model = _tiny_jepa(target_mode=mode)
        t_before = [p.clone() for p in model.teacher.parameters()]
        out = model.loss(poses, lengths, gm, compute_shuffle_gap=True)
        assert torch.isfinite(out["loss"])
        assert "shuffle_gap" in out and torch.isfinite(out["shuffle_gap"])
        out["loss"].backward()

        for p in model.teacher.parameters():
            assert p.grad is None
        assert model.mask_value.grad is not None and torch.isfinite(model.mask_value.grad).all()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.online.parameters())

        # Teacher unchanged until update_teacher is explicitly called.
        for a, b in zip(t_before, model.teacher.parameters()):
            assert torch.equal(a, b)

        with torch.no_grad():
            for p in model.online.parameters():
                p.add_(0.1)
        model.update_teacher(0.9)
        assert any(not torch.equal(a, b) for a, b in zip(t_before, model.teacher.parameters()))


def test_joint_time_jepa_sanitization_odd_length_and_gradients():
    torch.manual_seed(3)
    dists = default_manual_graph_distances()
    assert dists.shape == (N_MANUAL_GROUPS, N_MANUAL_GROUPS)
    assert (dists == dists.T).all() and (dists.diagonal() == 0).all()

    model = JointTimeJEPA(
        distances=dists, patch=2, width=48, heads=4, local_blocks=1, global_blocks=1,
        pred_width=48, pred_depth=2, pred_heads=4,
    )
    lengths = torch.tensor([19, 27])  # odd lengths!
    rot6 = torch.randn(2, 27, N_MANUAL_GROUPS, 6)
    gm, _ = MaskPolicy("C4", manual_only=True, patch=2).sample_batch(lengths, seed=5, max_len=27)

    # Pre-projection sanitization check: mutating hidden slots produces identical online H.
    valid = valid_frames(lengths, 27)
    avail = valid[..., None].expand(2, 27, N_MANUAL_GROUPS)
    hidden = gm[..., :N_MANUAL_GROUPS] & avail
    visible = avail & ~hidden
    rot6_mut = rot6.clone()
    rot6_mut[hidden] += 1000.0

    model.eval()
    with torch.no_grad():
        h1 = model.online(rot6, avail, visible, valid)
        h2 = model.online(rot6_mut, avail, visible, valid)
    assert torch.equal(h1, h2), "JointTimeEncoder leaked hidden rot6d values!"

    model.train()
    out = model.loss(rot6, lengths, gm)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for p in model.teacher.parameters():
        assert p.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.online.parameters())
