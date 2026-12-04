import pytest
import torch

from configs.experiments.morae_slp.pilot_receiver_slot_flow import generate
from methods.morae_slp.rollout_hand import aligned_hand_mse, match_phase, midpoint, reference_score
from slp.evaluation.smplx_fk import SMPLXJoints, smplx_dir, stats_dir
from slp.fingertip_fk import SigningEndpointLoss


def test_midpoint_uses_solver_state_with_optional_gradient():
    initial = torch.tensor([2.])
    first = torch.tensor([6.], requires_grad=True)
    target = torch.tensor([10.])
    assert midpoint(initial, first, target, "interpolation").item() == 6
    assert midpoint(initial, first, target, "detached").item() == 4
    assert not midpoint(initial, first, target, "detached").requires_grad
    midpoint(initial, first, target, "rollout").backward()
    torch.testing.assert_close(first.grad, torch.tensor([.5]))


def test_similarity_loss_preserves_handedness_and_has_finite_gradients():
    x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]], requires_grad=True)
    target = 2.5 * x.detach()[:, [1, 2, 0]] + torch.tensor([-1., 3., 2.])
    torch.testing.assert_close(aligned_hand_mse(x, target), torch.tensor(0.), atol=1e-10, rtol=0)
    mirrored = target * torch.tensor([-1., 1., 1.])
    residual = aligned_hand_mse(x, mirrored)
    assert residual.item() > .2
    residual.backward()
    assert torch.isfinite(x.grad).all()


def test_matching_local_occurrence_phase_respects_a_different_clock():
    pose = torch.arange(10.).reshape(1, 10, 1)
    origin = torch.tensor([[0., .5, 1., 1.]])
    other = torch.tensor([[0., .3, 1., 1.]])
    frames = torch.tensor([1, 5, 7])
    torch.testing.assert_close(match_phase(pose, origin, origin, frames), pose[:, frames])
    torch.testing.assert_close(match_phase(pose.half(), origin, other, frames).flatten(), torch.tensor([.4, 3.2, 6.]))


def test_alternate_geometry_fallback_equals_one_reference():
    loss = torch.tensor([.3, .6])
    torch.testing.assert_close(reference_score(loss, loss, .2), reference_score(loss, None, .2))
    assert reference_score(loss, loss / 2, .2) < reference_score(loss, None, .2)


def test_sparse_mesh_regression_matches_all_soke_hand_joints():
    pytest.importorskip("smplx")
    if not smplx_dir().exists() or not (stats_dir() / "mean.pt").exists():
        pytest.skip("SOKE rig is unavailable")
    q = (torch.randn(4, 133, generator=torch.Generator().manual_seed(102)) * .8).requires_grad_()
    observed = SigningEndpointLoss(None, full_hands=True).hands(q)
    _, left, right = SMPLXJoints("cpu")(q.detach().numpy())
    expected = torch.stack((left, right), dim=1)
    torch.testing.assert_close(observed, expected, atol=4e-6, rtol=1e-5)
    aligned_hand_mse(observed, expected.roll(1, 0)).mean().backward()
    assert torch.isfinite(q.grad).all()


def test_receiver_budget_path_counts_only_requested_hand_calls():
    class CountingField:
        def __init__(self):
            self.times = []

        def place(self, proximal, words, hidden):
            return proximal, None

        def endpoint_prediction(self, q, state, hint, support, h, tick):
            self.times.append(tick[0].item())
            return hint + .1

    atlas = torch.zeros(2, 12, 32, 4)
    atlas[..., 0] = 1.
    data = {"source": torch.zeros(1, 61, 133),
            "predicted": {"words": torch.tensor([[2, 3, 2]]), "donors": torch.tensor([[0, 1, 0]])}}
    stats = (torch.zeros(133), torch.ones(133), torch.zeros(133))
    index = torch.tensor([0])
    hint = generate(None, data, index, atlas, stats, fixed=True, raw=True)
    assert hint.shape == (1, 61, 32, 3)
    for steps, ticks in [(1, [0.]), (2, [0., .5])]:
        model = CountingField()
        generate(model, data, index, atlas, stats, fixed=True, raw=False, steps=steps)
        assert model.times == ticks
