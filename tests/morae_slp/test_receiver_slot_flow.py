import pytest
import torch

from configs.experiments.morae_slp.pilot_receiver_trust import apply_group_gate, matched_flat
from methods.morae_slp.receiver_slot_flow import (
    JOINTS,
    PROXIMAL,
    ReceiverSlotFlow,
    apply,
    bounds_from_logits,
    slot_hint,
)
from slp import geometry as G


def test_ordered_boundaries_ignore_padding_and_preserve_total_duration():
    logits = torch.tensor([[2., -2., 10.], [-100., 0., 6.]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    y = bounds_from_logits(logits, valid)
    torch.testing.assert_close(y[:, 0], torch.zeros(2))
    torch.testing.assert_close(y[:, -1], torch.ones(2), atol=1e-6, rtol=0.)
    d = y.diff(dim=-1)
    assert (d[valid] >= (torch.tensor([.125, .0833333])[:, None].expand_as(valid))[valid] - 1e-6).all()
    assert not d[~valid].any()


def test_slot_hint_is_differentiable_and_ignores_missing_exemplars():
    q = G.aa_to_quat(torch.zeros(2, 12, JOINTS, 3))
    r = torch.randn(2, 4, 8, JOINTS, 3, generator=torch.Generator().manual_seed(99)) * .1
    atlas = G.aa_to_quat(r)
    words = torch.tensor([[2, 3, 4, 0], [2, 3, 0, 0]])
    move = torch.randn(words.shape).requires_grad_()
    bounds = bounds_from_logits(move, words != 0)
    live = torch.tensor([[False, True, True, False], [False, False, False, False]])
    hint, support = slot_hint(q, atlas, bounds, live)
    assert not support[1].any()
    torch.testing.assert_close(apply(q, hint)[1], q[1])
    hint.square().mean().backward()
    assert torch.isfinite(move.grad).all()
    assert move.grad[0, :3].abs().sum() > 0


@pytest.mark.parametrize("batch", [1, 7])
def test_zero_initialized_residual_equals_retrieval_baseline(batch):
    model = ReceiverSlotFlow(12, width=32).eval()
    data = torch.zeros(batch, 9, len(PROXIMAL))
    words = torch.tensor([[2, 3, 0]]).expand(batch, -1)
    h, b = model.place(data, words)
    torch.testing.assert_close(b, torch.tensor([[0., .5, 1., 1.]]).expand(batch, -1))
    x = torch.randn(batch, 9, JOINTS, 3)
    q = G.aa_to_quat(x)
    result = model.endpoint_prediction(q, x, x / 2, torch.ones(batch, 9), h, torch.ones(batch))
    torch.testing.assert_close(result, x / 2)


def test_flat_control_matches_total_angular_change_of_learned_gate():
    rng = torch.Generator().manual_seed(815)
    d = torch.randn(3, 14, JOINTS, 3, generator=rng) * .2
    d[2] = 0
    a = torch.rand(3, 14, 2, generator=rng)
    b = matched_flat(d, a)
    left, right = (apply_group_gate(d, g).square() for g in (a, b))
    torch.testing.assert_close(left[..., :2, :].sum((1, 2, 3)),
                               right[..., :2, :].sum((1, 2, 3)))
    torch.testing.assert_close(left[..., 2:, :].sum((1, 2, 3)),
                               right[..., 2:, :].sum((1, 2, 3)))
    assert torch.isfinite(b).all()
