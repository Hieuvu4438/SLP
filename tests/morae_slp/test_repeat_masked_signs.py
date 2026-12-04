import pytest
import torch

from configs.experiments.morae_slp.pilot_repeat_masked_signs import (
    hardness,
    linked,
    score_energy,
    split_rows,
    views,
)
from configs.experiments.morae_slp.probe_repeat_masked_variation import different_caption_permutation


def row(split, signer, caption, transcript, word="middle", context=("left", "right")):
    return dict(split=split, signer=signer, caption=caption, transcript=transcript,
                word=word, context=context, index=1, duration=8, ordinal=.5)


def test_split_filters_signer_caption_and_full_transcript_independently():
    rows = [
        row("val", "a", "held", "left middle right"),
        row("val", "b", "other", "left other right"),
        row("train", "a", "fresh", "a separate gloss sequence"),
        row("train", "b", "held", "different gloss sequence"),
        row("train", "b", "fresh", "left middle right"),
        row("train", "b", "fresh", "fresh gloss sequence"),
    ]
    assert split_rows(rows, 0) == ([5], [0], ["a"])


def test_repeated_views_and_wrong_captions_respect_matching_keys():
    rows = [
        row("val", "a", "source", "source sequence"),
        row("val", "b", "source", "source sequence"),
        row("val", "b", "source", "a different transcription"),
        row("val", "a", "same caption wrong signer", "different", "different"),
        row("val", "b", "exact wrong", "different", "different"),
        row("val", "b", "near wrong", "separate", "different", ("left", "other")),
    ]
    groups = linked(rows, range(len(rows)))
    assert groups == [(0, 1)]
    assert {frozenset(pair) for pair in views(groups, disjoint=True)} == {frozenset({0, 1})}
    assert hardness(rows, [(0, 1)], range(len(rows))) == [(0, 4)]
    assert hardness(rows, [(0, 1)], range(len(rows)), near=True) == [(0, 5)]


def test_energy_observations_are_unordered_and_many_samples_are_not_counted_as_references():
    draws = torch.tensor([[[0.], [1.], [2.]]])
    repeat = torch.tensor([[[0.], [2.]]])
    expected = torch.tensor([1 / 3])
    torch.testing.assert_close(score_energy(draws, repeat), expected, rtol=.001, atol=.0001)
    torch.testing.assert_close(score_energy(draws, repeat.flip([1])), expected, rtol=.001, atol=.0001)


def test_permutation_preserves_all_donor_samples_and_exchanges_captions():
    names = ["a", "c", "a", "b", "c", "b", "a", "d"]
    donors = different_caption_permutation(names, list(reversed(range(len(names)))))
    assert sorted(donors) == list(range(len(names)))
    assert all(a != names[i] for a, i in zip(names, donors, strict=True))
    with pytest.raises(ValueError):
        different_caption_permutation(["a", "a", "b"], [0, 1, 2])
