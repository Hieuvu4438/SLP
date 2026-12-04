from functools import partial
from types import SimpleNamespace

import pytest
import torch

from methods.articulator_spectral_flow.flow import flow_loss
from methods.articulator_spectral_flow.method import Method
from methods.articulator_spectral_flow.representation import PART_CHANNELS, WIDTH


def test_target_flow_samples_conditional_donor_interval_without_pose_leak_at_arrival(monkeypatch):
    import methods.articulator_spectral_flow.flow as flow_module

    target = torch.full((2, 40, WIDTH), 4.)
    donor = torch.ones_like(target)
    lengths = torch.full((2,), 40)
    mask = torch.ones(2, 40, dtype=torch.bool)
    words = torch.ones(2, 3, 2)
    word_mask = torch.ones(2, 3, dtype=torch.bool)
    monkeypatch.setattr(flow_module.torch, "randn", lambda *a, **k: torch.full_like(target, 2.))
    u = torch.tensor([0., .5])
    monkeypatch.setattr(flow_module.torch, "rand", lambda *a, **k: u)

    class Oracle:
        @staticmethod
        def uncondition(prompt, drop):
            assert not drop.any()
            return prompt

        def __call__(self, state, time, prompt, *args):
            # x_tau = .75 * 2 + .25 * 1; the first member has u=0.
            torch.testing.assert_close(time, torch.tensor([.25, .625]))
            torch.testing.assert_close(state[0], torch.full_like(state[0], 1.75))
            torch.testing.assert_close(state[1], torch.full_like(state[1], 2.875))
            return target

    cfg = dict(coupling="independent", cutoff_hz=3., spectral_ot_strength=.02, text_dropout=0.,
               prediction="target", detail_weight=0., rotation_weight=0., fk_weight=0.)
    value, metrics = flow_loss(Oracle(), None, words, word_mask, target, lengths,
                               lengths.float(), mask, None, cfg, donor_motion=donor, source_time=.25)
    assert value == 0 and metrics["flow"] == 0


@pytest.mark.parametrize(("source_dropout", "source_uniform_mix", "first_draw", "first_state"), [
    (.2, 0., .1, 1.5),
    (0., .4, .2, 1.625),
])
def test_source_augmentation_scales_donor_without_changing_time_or_caption(
        monkeypatch, source_dropout, source_uniform_mix, first_draw, first_state):
    import methods.articulator_spectral_flow.flow as flow_module

    target = torch.full((2, 40, WIDTH), 4.)
    lengths = torch.full((2,), 40)
    mask = torch.ones(2, 40, dtype=torch.bool)
    words = torch.ones(2, 3, 2)
    word_mask = torch.ones(2, 3, dtype=torch.bool)
    monkeypatch.setattr(flow_module.torch, "randn", lambda *a, **k: torch.full_like(target, 2.))
    draws = iter((torch.zeros(2), torch.tensor([first_draw, .9])))
    monkeypatch.setattr(flow_module.torch, "rand", lambda *a, **k: next(draws))

    class Oracle:
        @staticmethod
        def uncondition(prompt, drop):
            assert not drop.any()
            return prompt

        def __call__(self, state, time, prompt, *args):
            torch.testing.assert_close(time, torch.tensor([.25, .25]))
            torch.testing.assert_close(state[0], torch.full_like(state[0], first_state))
            torch.testing.assert_close(state[1], torch.full_like(state[1], 1.75))
            assert prompt.all()
            return target

    cfg = dict(coupling="independent", cutoff_hz=3., spectral_ot_strength=.02, text_dropout=0.,
               prediction="target", detail_weight=0., rotation_weight=0., fk_weight=0.)
    value, _ = flow_loss(Oracle(), None, words, word_mask, target, lengths, lengths.float(), mask,
                         None, cfg, donor_motion=torch.ones_like(target), source_time=.25,
                         source_dropout=source_dropout, source_uniform_mix=source_uniform_mix)
    assert value == 0


@pytest.mark.parametrize(("sampler", "expected", "scales"), [
    ({}, 1.75, (1., 1.)),
    ({"retrieval_gain": .4}, 1.6, (1., 1.)),
    ({"retrieval_dc_gain": .7}, 1.75, (.7, 1.)),
    ({"retrieval_dynamics_gain": .7}, 1.75, (1., .7)),
    ({"retrieval_dc_gain": 0., "retrieval_dynamics_gain": 0.}, 1.5, None),
    ({"retrieval_gain": 0.}, 1.5, None),
    ({"use_retrieval": False}, 1.5, None),
])
def test_sampler_gain_preserves_donor_source_time(sampler, expected, scales):
    noise = torch.full((2, 3, WIDTH), 2.)
    requests = []

    def source_motion(meta, lengths, fps, frames, *, dc_scale, dynamics_scale):
        requests.append((frames, dc_scale, dynamics_scale))
        return torch.ones_like(noise)

    method = SimpleNamespace(retrieval_source_time=.25, hparams={"sampler": sampler},
                             _source_motion=source_motion)
    start, time = Method.prepare_start(method, noise, None, None, None)
    assert time == .25
    assert requests == ([] if scales is None else [(noise.shape[1], *scales)])
    torch.testing.assert_close(start, torch.full_like(noise, expected))


@pytest.mark.parametrize(("part", "groups", "dc_gain", "dynamics_gain"), [
    ("arms", PART_CHANNELS[1:3], .35, 1.),
    ("hands", PART_CHANNELS[3:7], 0., 0.),
])
def test_regional_dc_attenuation_preserves_other_channels(part, groups, dc_gain, dynamics_gain):
    noise = torch.full((2, 48, WIDTH), 2.)
    lengths = torch.tensor([48, 40])
    fps = torch.full((2,), 24.)
    oscillation = .25 * torch.cos(torch.pi * (torch.arange(48) + .5) / 48)
    template = (1 + oscillation[None, :, None]).expand_as(noise).clone()
    bank = SimpleNamespace(encode=lambda captions, device: (template, torch.tensor([True, True])))
    sampler = {"retrieval_dynamics_gain": dynamics_gain}
    method = SimpleNamespace(retrieval_source_time=.25, device="cpu", donor_bank=bank,
                             retrieval_proximal_gain=.5, retrieval_dc_gain=.8, retrieval_dynamics_gain=1.,
                             hparams={"sampler": sampler, "flow": {"cutoff_hz": 3.}})
    method._source_motion = partial(Method._source_motion, method)
    meta = [{"text": "donor"}] * 2
    baseline, _ = Method.prepare_start(method, noise, meta, lengths, fps)
    donor_dc = method._source_motion(meta, lengths, fps, 48, dynamics_scale=0.)

    sampler.update(retrieval_dc_gain=dc_gain, retrieval_dc_part=part)
    state, time = Method.prepare_start(method, noise, meta, lengths, fps)
    requested_change = torch.zeros_like(donor_dc)
    channels = [channel for group in groups for channel in group]
    requested_change[..., channels] = (dc_gain - 1.) * donor_dc[..., channels]
    assert time == .25
    assert donor_dc[0, 0, channels].abs().min() > 0
    torch.testing.assert_close(state, baseline + time * requested_change)
