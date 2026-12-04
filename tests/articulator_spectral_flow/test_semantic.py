import pytest
import torch

from methods.articulator_spectral_flow.semantic import SemanticFeatureLoss
from slp.pose_encoder import PoseEncoder


def test_semantic_loss_only_backpropagates_through_conditioned_valid_poses():
    teacher = SemanticFeatureLoss(PoseEncoder(16, d=32, layers=1))
    baseline = torch.randn(2, 14, 133)
    candidate = torch.randn_like(baseline, requires_grad=True)
    mask = torch.arange(14)[None] < torch.tensor([[9], [14]])
    weights = torch.tensor([.1, .7])
    loss = teacher(candidate, baseline, mask, weights, torch.tensor([True, False]))
    loss.backward()

    assert loss.item() > 0
    assert torch.count_nonzero(candidate.grad[0, :9]) > 0
    assert torch.count_nonzero(candidate.grad[0, 9:]) == 0
    assert torch.count_nonzero(candidate.grad[1]) == 0
    assert all(p.grad is None for p in teacher.parameters())
    visible_only = teacher(candidate[:1, :9], baseline[:1, :9], mask[:1, :9],
                           weights[:1], torch.tensor([True]))
    assert visible_only.item() == pytest.approx(loss.item(), abs=2e-6)


def test_load_teacher_from_pose_encoder_prefix_only(tmp_path):
    encoder = PoseEncoder(16, d=32, layers=2, max_len=64)
    weights = {f"penc.{k}": v for k, v in encoder.state_dict().items()}
    weights["lm.project"] = torch.randn(4, 4)
    path = tmp_path / "bt.pt"
    torch.save(weights, path)
    rng = torch.get_rng_state().clone()
    teacher = SemanticFeatureLoss.load(path)
    assert torch.equal(torch.get_rng_state(), rng)
    assert teacher.encoder.training is False
    for name, value in teacher.encoder.state_dict().items():
        torch.testing.assert_close(value, encoder.state_dict()[name])


@pytest.mark.parametrize("prediction", ["target", "velocity"])
def test_semantic_loss_composes_with_flow_endpoint_and_preserves_base_loss(prediction):
    import numpy as np
    from torch import nn

    from methods.articulator_spectral_flow.flow import flow_loss
    from methods.articulator_spectral_flow.representation import PoseCodec

    class Denoiser(nn.Module):
        def __init__(self, state):
            super().__init__()
            self.endpoint = nn.Parameter(state.detach().clone())

        def uncondition(self, text, dropped):
            return text.masked_fill(dropped[:, None, None], 0)

        def forward(self, state, t, text, text_mask, lengths, fps, mask, grid):
            return self.endpoint

    torch.manual_seed(235)
    codec = PoseCodec(np.zeros(133), np.ones(133), torch.zeros(41, 3))
    x = codec.encode(torch.randn(2, 16, 133) * .03)
    model = Denoiser(codec.encode(torch.randn(2, 16, 133) * .05))
    teacher = SemanticFeatureLoss(PoseEncoder(16, d=32, layers=1))
    lens = torch.tensor([12, 16])
    pose_mask = torch.arange(16)[None] < lens[:, None]
    config = {"prediction": prediction, "coupling": "independent", "cutoff_hz": 3.,
              "spectral_ot_strength": 0., "text_dropout": 0., "detail_weight": 0.,
              "rotation_weight": 0., "fk_weight": 0., "semantic_weight": .5}
    args = (model, codec, torch.zeros(2, 3, 4), torch.ones(2, 3, dtype=torch.bool),
            x, lens, torch.full((2,), 25.), pose_mask, None, config)
    base, _ = flow_loss(*args, generator=torch.Generator().manual_seed(542))
    with_teacher, terms = flow_loss(*args, generator=torch.Generator().manual_seed(542),
                                    semantic_teacher=teacher)
    assert with_teacher.item() == pytest.approx(base.item() + .5 * terms["semantic"].item())
    (with_teacher - base).backward()
    assert torch.isfinite(model.endpoint.grad).all()
    assert torch.count_nonzero(model.endpoint.grad[0, :12]) > 0
    assert torch.count_nonzero(model.endpoint.grad[0, 12:]) == 0
    assert all(param.grad is None for param in teacher.parameters())
