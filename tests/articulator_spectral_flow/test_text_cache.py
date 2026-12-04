import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_spectral_flow.text_cache import FrozenTextCache


class FakeTextEncoder:
    trained = False

    def __init__(self):
        self.calls = []

    def __call__(self, captions, language_ids):
        self.calls.append(list(zip(captions, language_ids.tolist(), strict=True)))
        sequences = [torch.stack((torch.arange(len(caption) + 2),
                                  torch.full((len(caption) + 2,), language)), dim=-1).float()
                     for caption, language in self.calls[-1]]
        masks = []
        for seq in sequences:
            active = torch.ones(len(seq), dtype=torch.bool)
            active[1] = False
            masks.append(active)
        return pad_sequence(sequences, batch_first=True), pad_sequence(masks, batch_first=True)


def test_text_cache_deduplicates_respects_languages_and_preserves_masks():
    encoder = FakeTextEncoder()
    cache = FrozenTextCache(encoder, 1)
    languages = torch.tensor([0, 2, 0])
    tokens, mask = cache.encode(["short", "short", "short"], languages)
    base, base_mask = FakeTextEncoder()(["short", "short", "short"], languages)
    torch.testing.assert_close(tokens, base)
    assert mask.equal(base_mask)
    assert len(encoder.calls) == 1
    assert encoder.calls[0] == [("short", 0), ("short", 2)]
    assert len(cache.rows) == 2

    late_captions = ["short", "longer caption"]
    late_ids = torch.tensor([2, 0])
    later, later_mask = cache.encode(late_captions, late_ids)
    expected, expected_mask = FakeTextEncoder()(late_captions, late_ids)
    torch.testing.assert_close(later, expected)
    assert later_mask.equal(expected_mask)
    assert encoder.calls[1] == [("longer caption", 0)]


def test_cache_eviction_keeps_assembled_batch_intact():
    encoder = FakeTextEncoder()
    cache = FrozenTextCache(encoder, 31 / (1024 * 1024))
    tokens, _ = cache.encode(["x", "y", "x"], torch.tensor([0, 1, 0]))
    assert tokens[0].equal(tokens[2])
    assert len(cache.rows) == 1
    assert cache.size <= cache.budget
    cache.encode(["x"], torch.tensor([0]))
    assert encoder.calls[-1] == [("x", 0)]


def test_cache_rejects_trainable_encoder_and_recomputes_under_autocast():
    encoder = FakeTextEncoder()
    encoder.trained = True
    with pytest.raises(ValueError, match="frozen"):
        FrozenTextCache(encoder, 1)
    encoder.trained = False
    cache = FrozenTextCache(encoder, 1)
    cache.encode(["x"], torch.tensor([0]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cache.encode(["x"], torch.tensor([0]))
        cache.encode(["x"], torch.tensor([0]))
    assert len(encoder.calls) == 2
