import json

import numpy as np
import pytest
import torch

from configs.experiments.articulator_spectral_flow.compare_dev import (
    index_unique,
    intervention_pairs,
    paired_difference,
    read_archive,
)
from configs.experiments.articulator_spectral_flow.probe_caption import intervention_stats
from methods.articulator_spectral_flow.representation import PoseCodec


def test_archive_alignment_is_strict_and_accepts_legacy_keys(tmp_path):
    path = tmp_path / "predictions.npz"
    pose = np.zeros((4, 133), dtype=np.float32)
    np.savez(path, **{"dev/a": pose})
    assert set(read_archive(path, {"dev__a"}, False)) == {"dev__a"}
    assert set(read_archive(path, {"dev__a", "dev__b"}, True)) == {"dev__a"}
    with pytest.raises(ValueError, match="1 missing"):
        read_archive(path, {"dev__a", "dev__b"}, False)
    with pytest.raises(ValueError, match="1 unknown"):
        read_archive(path, {"dev__b"}, True)
    with pytest.raises(ValueError, match="ambiguous"):
        index_unique(["dev/a", "dev__a"])


def test_intervention_does_not_recompute_or_reorder_pairs(tmp_path):
    path = tmp_path / "intervention.json"
    names = ["dev/c", "dev/b", "dev/a", "dev/d"]
    path.write_text(json.dumps({"caption_roles": [
        ["dev/a", "dev__c"], ["dev/c", "dev/a"], ["dev/d", "dev/b"], ["dev/b", "dev/d"],
    ]}))
    assert intervention_pairs(path, names) == [(2, 0), (1, 3)]
    with pytest.raises(ValueError, match="cover"):
        intervention_pairs(path, names[:-1])
    path.write_text(json.dumps({"caption_roles": [["dev/a", "dev/c"], ["dev/c", "dev/b"],
                                                 ["dev/b", "dev/d"], ["dev/d", "dev/a"]]}))
    with pytest.raises(ValueError, match="reciprocal"):
        intervention_pairs(path, names)


def test_bootstrap_pairs_before_resampling():
    baseline = np.arange(4) * 1e4
    candidate = baseline - .25
    result = paired_difference(candidate, baseline, np.array([[0, 0, 1, 2], [0, 3, 3, 2]]))
    assert result == {"mean": -.25, "ci95_clip_bootstrap": [-.25, -.25]}


def test_caption_rotation_effect_ignores_padding_and_preserves_identity():
    from types import SimpleNamespace

    codec = PoseCodec(np.zeros(133), np.ones(133), torch.zeros(41, 3))
    method = SimpleNamespace(codec=codec, hparams={"flow": {"cutoff_hz": 3}})
    original = torch.zeros(2, 24, 133)
    changed = original.clone()
    changed[0, :16, 24] = torch.pi / 2  # left wrist rotation by 90 degrees
    changed[0, 16:, :] = 5
    length = torch.tensor([16, 24])
    fps = torch.tensor([24, 24])
    stats = intervention_stats(method, original, changed, length, fps)
    assert stats["left_wrist"]["rotation_deg"] == pytest.approx([90, 0])
    assert stats["right_wrist"]["rotation_deg"] == [0, 0]
    assert stats["left_wrist"]["delta_high_fraction"] == pytest.approx([0, 0], abs=1e-6)


def test_length_bucketing_reduces_padding_and_resumes():
    from methods.articulator_spectral_flow.batching import LengthBucketBatches

    lengths = [40 + (i * 37 % 210) for i in range(121)]
    seed = torch.Generator().manual_seed(100)
    perm = torch.randperm(len(lengths), generator=seed).tolist()
    random_batches = [perm[i:i + 8] for i in range(0, len(perm), 8)]
    order = torch.Generator().manual_seed(100)
    sampler = LengthBucketBatches(lengths, 8, 5, order)
    epoch = list(sampler)

    def padded(batches):
        return sum(len(batch) * max(lengths[i] for i in batch) for batch in batches)

    assert padded(epoch) < padded(random_batches)
    assert sorted(index for batch in epoch for index in batch) == list(range(len(lengths)))
    assert len(epoch) == len(sampler)
    snapshot = order.get_state()
    next_epoch = list(sampler)
    order.set_state(snapshot)
    assert list(sampler) == next_epoch


def test_motion_summary_separates_absolute_energy_and_fraction():
    from configs.experiments.articulator_spectral_flow.measure_motion import motions

    codec = PoseCodec(np.zeros(133), np.ones(133), torch.zeros(41, 3))
    frame = np.arange(100) + .5
    pose = np.zeros((100, 133), dtype=np.float32)
    pose[:, 24] = .02 * np.cos(np.pi * frame * 8 / 100)
    pose[:, 30] = .02 * np.cos(np.pi * frame * 56 / 100)
    values = motions(codec, pose, 25)
    assert values.shape == (9,)
    assert values[3] < .001  # almost all wrist power at 1 Hz
    assert values[4] > .999  # almost all finger power at 7 Hz
    assert values[5] > 100 * values[7]  # absolute RMS still reports separate bands
    assert values[8] > 100 * values[6]


def test_phase_probe_decomposes_gain_and_detects_known_delay():
    from configs.experiments.articulator_spectral_flow.compare_phase import form_stats

    length = 128
    axis = np.arange(length)
    signal = np.exp(-((axis - 53) / 8)**2)[:, None]
    centered = signal - signal.mean(0)
    gain = form_stats(.5 * signal + 4, signal, 13)
    assert gain["mse"] == pytest.approx(.25 * np.mean(centered**2))
    assert gain["mse"] == pytest.approx(gain["amplitude_mse"])
    assert gain["form_mse"] == pytest.approx(0)
    assert gain["form_cosine"] == pytest.approx(1)
    assert gain["fit_rms_mse"] == pytest.approx(0)
    assert gain["fit_rms_mse_delta"] == pytest.approx(-gain["mse"])
    shifted = form_stats(np.roll(signal, 8, axis=0), signal, 13)
    assert shifted["amplitude_mse"] == pytest.approx(0)
    assert shifted["form_mse"] > 0
    assert shifted["best_shift_progress"] == pytest.approx(8 / 127)
    assert shifted["best_shift_cos"] == pytest.approx(1)


def test_phase_probe_marks_constant_directions_undefined():
    from configs.experiments.articulator_spectral_flow.compare_phase import form_stats, summarize

    rows = [form_stats(np.ones((32, 1)), np.arange(32)[:, None], 3)]
    summary = summarize(rows)
    assert summary["defined_shift_clips"] == 0
    assert summary["form_cosine"] is None
    assert summary["amplitude_error_fraction"] == pytest.approx(1)


def test_envelope_compares_onset_time_without_penalizing_direction():
    from configs.experiments.articulator_spectral_flow.compare_phase import envelope_stats

    signal = np.exp(-((np.arange(128) - 52) / 5)**2)[:, None]
    same_timing = envelope_stats(-.25 * signal, signal, 13)
    assert same_timing["envelope_w1_progress"] == pytest.approx(0)
    assert same_timing["envelope_zero_shift_cos"] == pytest.approx(1)
    delay = envelope_stats(np.roll(signal, 7, axis=0), signal, 13)
    assert delay["envelope_w1_progress"] == pytest.approx(7 / 127)
    assert delay["envelope_best_shift_cos"] == pytest.approx(1)


def test_pair_bootstrap_labels_the_resampled_unit():
    from configs.experiments.articulator_spectral_flow.compare_dev import paired_difference

    draws = np.array([[0, 0, 1], [1, 2, 2]])
    result = paired_difference([3., 4., 5.], [2., 3., 4.], draws, unit="pair")
    assert result == {"mean": 1., "ci95_pair_bootstrap": [1., 1.]}


def test_reciprocal_effect_compares_matched_swaps_not_raw_arm_scores():
    from configs.experiments.articulator_spectral_flow.compare_dev import reciprocal_effects

    losses = {
        "reference": [3., 5.], "reference_swap": [4., 6.],
        "candidate": [2., 3.], "candidate_swap": [5., 6.],
    }
    geometry = reciprocal_effects(losses, "reference", higher_is_better=False)
    assert geometry["pairs"] == 2
    assert geometry["effect"]["reference"]["mean"] == 1.
    assert geometry["effect"]["candidate"]["mean"] == 3.
    assert geometry["delta_vs_baseline"]["candidate"]["mean"] == 2.

    margins = {name: [-2 * value for value in series] for name, series in losses.items()}
    assert reciprocal_effects(margins, "reference", higher_is_better=True) == geometry
    assert not reciprocal_effects(losses, "absent", higher_is_better=False)
