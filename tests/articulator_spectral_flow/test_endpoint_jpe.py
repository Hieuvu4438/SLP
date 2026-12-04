import pytest
import torch

from methods.articulator_spectral_flow.endpoint_jpe import endpoint_jpe
from slp.fingertip_fk import SigningEndpointLoss


def test_endpoint_error_is_group_balanced_and_prioritizes_late_progress():
    body = torch.zeros(2, 3, 8, 3, requires_grad=True)
    hand = torch.zeros(2, 3, 2, 21, 3, requires_grad=True)
    fit_body = torch.zeros_like(body)
    fit_hand = torch.ones_like(hand)
    loss = endpoint_jpe((body, hand), (fit_body, fit_hand), torch.tensor([0., 1.]))
    assert loss.item() == pytest.approx((1 + 3 / 4)**.5 - 1)
    loss.backward()
    assert torch.isfinite(body.grad).all() and torch.isfinite(hand.grad).all()
    assert not body.grad.any() and not hand.grad[0].any()
    assert hand.grad[1].abs().sum() > 0


def test_landmarks_remove_global_translation_and_wrist_offsets(monkeypatch):
    rig = SigningEndpointLoss.__new__(SigningEndpointLoss)
    torch.nn.Module.__init__(rig)
    rig.register_buffer("hand_regressor", torch.eye(42))
    motion = torch.randn(2, 3, 133)
    joints = torch.randn(6, 23, 3)
    points = torch.randn(6, 42, 3)
    monkeypatch.setattr(rig, "_skinned_points", lambda _: (joints, points))
    body, hand = rig.benchmark_landmarks(motion)
    assert body.shape == (2, 3, 8, 3)
    assert hand.shape == (2, 3, 2, 21, 3)
    assert not hand[..., 0, :].any()
    torch.testing.assert_close(body.reshape(6, 8, 3)[:, 7], 100 * (points[:, 10] - joints[:, 0]))
    shift = torch.rand(6, 1, 3)
    monkeypatch.setattr(rig, "_skinned_points", lambda _: (joints + shift, points + shift))
    moved = rig.benchmark_landmarks(motion)
    torch.testing.assert_close(moved[0], body, rtol=1e-5, atol=3e-5)
    torch.testing.assert_close(moved[1], hand, rtol=1e-5, atol=3e-5)
