import torch

from methods.morae_slp.articulator_clock import broadcast_parts, endpoint_step, joint_path, schedule


def test_asymmetric_schedule_preserves_gaussian_and_data_endpoints():
    noise, data = torch.randn(2, 4, 133), torch.randn(2, 4, 133)
    for time, endpoint in ((0., noise), (1., data)):
        progress, tangent = schedule(torch.full((2,), time), .64)
        torch.testing.assert_close(joint_path(data, noise, progress), endpoint)
        assert (tangent > 0).all()


def test_joint_tangent_matches_a_centered_finite_difference():
    noise, data = (torch.randn(2, 4, 133, dtype=torch.float64) for _ in range(2))
    time = torch.tensor([0.3, 0.7], dtype=torch.float64)
    shift, delta = .6, 1e-5
    _, tangent = schedule(time, shift)
    p = [joint_path(data, noise, schedule(t, shift)[0]) for t in (time - delta, time + delta)]
    torch.testing.assert_close((p[1] - p[0]) / (2 * delta),
                               (data - noise) * broadcast_parts(tangent, data))


def test_zero_shift_applies_same_progress_to_every_joint():
    noise, data = torch.randn(4, 4, 133), torch.randn(4, 4, 133)
    time = torch.linspace(0, 1, 4)
    progress, slope = schedule(time, 0.)
    torch.testing.assert_close(joint_path(data, noise, progress),
                               torch.lerp(noise, data, time[:, None, None]))
    torch.testing.assert_close(slope, torch.ones_like(slope))


def test_exact_endpoint_step_follows_an_oracle_sample_path():
    noise, data = torch.randn(2, 4, 133), torch.randn(2, 4, 133)
    time, next_time = torch.tensor([0.42, 0.8]), torch.tensor([0.64, 1.0])
    first, last = [schedule(t, .6)[0] for t in (time, next_time)]
    state = joint_path(data, noise, first)
    torch.testing.assert_close(endpoint_step(state, data, first, last),
                               joint_path(data, noise, last))
