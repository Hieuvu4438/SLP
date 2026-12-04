import torch

from methods.morae_slp.flow import training_pair
from methods.morae_slp.retimed_flow import retimed_training_pair


def test_retimed_path_reaches_both_original_endpoints():
    rng = torch.Generator().manual_seed(42)
    target = torch.randn(2, 11, 3, generator=rng)
    noise = torch.randn(2, 11, 3, generator=rng)
    grid = torch.linspace(0, 1, target.shape[1])
    warp = torch.stack((grid.square(), grid.sqrt()))
    for time, endpoint in ((0, noise), (1, target)):
        state, _ = retimed_training_pair(target, noise, torch.full((2,), time), warp)
        torch.testing.assert_close(state, endpoint, rtol=0, atol=0)


def test_identity_retiming_recovers_the_linear_flow():
    rng = torch.Generator().manual_seed(36)
    target = torch.randn(2, 61, 4, generator=rng, dtype=torch.float64)
    noise = torch.randn(2, 61, 4, generator=rng, dtype=target.dtype)
    grid = torch.linspace(0, 1, target.shape[1], dtype=target.dtype).expand(2, -1)
    times = torch.tensor([0.42, 0.8], dtype=target.dtype)
    actual = retimed_training_pair(target, noise, times, grid)
    expected = training_pair(target, noise, times)
    for retimed, linear in zip(actual, expected, strict=True):
        torch.testing.assert_close(retimed, linear, atol=1e-12, rtol=1e-12)


def test_retimed_tangent_matches_finite_difference():
    rng = torch.Generator().manual_seed(77)
    target = torch.randn(2, 17, 3, generator=rng, dtype=torch.float64)
    noise = torch.randn(2, 17, 3, generator=rng, dtype=target.dtype)
    grid = torch.linspace(0, 1, target.shape[1], dtype=target.dtype)
    warp = torch.stack((grid.square(), grid.sqrt()))
    times = torch.tensor([0.39, 0.62], dtype=target.dtype)
    delta = 1e-5
    _, actual = retimed_training_pair(target, noise, times, warp)
    before, _ = retimed_training_pair(target, noise, times - delta, warp)
    after, _ = retimed_training_pair(target, noise, times + delta, warp)
    torch.testing.assert_close(actual, (after - before) / (2 * delta), atol=1e-7, rtol=1e-7)


def test_clock_metadata_preserves_pose_dtype():
    target = torch.zeros(2, 11, 3, dtype=torch.float32)
    warp = torch.linspace(0, 1, 11, dtype=torch.float64).expand(2, -1)
    state, tangent = retimed_training_pair(target, target, torch.full((2,), 0.5), warp)
    assert state.dtype == tangent.dtype == target.dtype
