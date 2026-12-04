import torch
from torch import nn

from methods.articulator_spectral_flow.caption_response import (
    caption_response_loss,
    duration_matched_pairs,
    lowpass_delta,
)
from methods.articulator_spectral_flow.representation import WIDTH
from methods.articulator_spectral_flow.spectral import SpectralGrid


def test_caption_pairs_respect_near_duration_language_and_duplicates():
    rows = [{"src": lang, "text": txt} for lang, txt in (
        ("csl", "A"), ("csl", " a "), ("csl", "b"), ("csl", "c"),
        ("phoenix", "d"), ("phoenix", "e"),
    )]
    assert duration_matched_pairs(rows, [40, 42, 44, 200, 50, 51], 3) == [[0, 2], [4, 5]]
    assert duration_matched_pairs(rows, [40, 42, 44, 200, 50, 51], 1) == [[0, 2]]


def test_caption_shape_loss_ignores_only_high_frequency_and_unrelated_parts():
    length = torch.tensor([48])
    grid = SpectralGrid(length, 48, torch.tensor([24.]), 3.)
    t = torch.arange(48, dtype=torch.float64) + .5
    x = torch.zeros(1, 48, WIDTH)
    y = x.clone()
    y[:, :, 60] = torch.cos(20. * torch.pi * t / 48).float()
    y[:, :, 0] = 8.
    y[:, :, -1] = 8.
    assert lowpass_delta(y, x, grid).item() < 1e-10
    y[:, :, 60] += 1.0
    assert lowpass_delta(y, x, grid).item() > .0005


def test_caption_forward_shares_noise_and_duration_and_restores_training():
    class Instrumented(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(.5))

        def forward(self, x, t, text, text_mask, lengths, fps, mask, grid):
            assert not self.training and not t.any()
            assert torch.equal(x[::2], x[1::2])
            assert torch.equal(mask[::2], mask[1::2])
            assert lengths.tolist() == [40, 40]
            return self.scale * text[:, :1, :].expand_as(x)

    model = Instrumented().train()
    len_ = torch.tensor([40, 44])
    target = torch.ones(2, 44, WIDTH)
    target[1] *= 2
    text_mask = torch.ones(2, 1, dtype=torch.bool)
    rows = [{"text": x, "src": "how2sign"} for x in ("a", "b")]
    values = caption_response_loss(model, lambda *_: None, target[:, :1], text_mask, target, len_,
                                   torch.ones(2) * 24, torch.randn_like(target), rows,
                                   {"cutoff_hz": 3, "caption_response_pairs": 1}, "target")
    assert model.training
    torch.testing.assert_close(values, torch.tensor(.125))
    values.backward()
    assert model.scale.grad.item() < 0
