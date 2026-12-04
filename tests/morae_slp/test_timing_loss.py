import torch

from methods.morae_slp.timing_loss import relative_timing_loss, timing_projection


def test_common_retiming_has_no_differential_component():
    ramp = torch.arange(15, dtype=torch.float32)[None, :, None]
    slope = torch.linspace(1, 4, 133)[None, None, :]
    anchor = ramp * slope
    error = slope.expand_as(anchor)
    assert timing_projection(error, anchor).item() < 1e-10
    assert timing_projection(error, anchor, shared_direction=True).item() > 1


def test_opposite_retiming_is_penalized_and_noisy_anchor_is_detached():
    ramp = torch.arange(15, dtype=torch.float32)[None, :, None]
    anchor = ramp.expand(1, -1, 133).clone().requires_grad_()
    error = torch.ones_like(anchor)
    error[:, :, 30:120].neg_()
    error.requires_grad_()
    loss = relative_timing_loss(error, anchor, torch.tensor([0.9]))
    loss.backward()
    assert loss.item() > 1
    assert error.grad.norm().item() > 0
    assert anchor.grad is None
