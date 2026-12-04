from types import SimpleNamespace

import pytest
import torch
from torch import nn

from methods.articulator_spectral_flow.method import Method
from slp.sign_text import TextEncoder


class ToyMBart(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 4)
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
        self.layer_norm = nn.LayerNorm(4)

    def forward(self, *, input_ids, attention_mask):
        x = self.emb(input_ids) * attention_mask[..., None]
        for layer in self.layers:
            x = x + layer(x)
        return SimpleNamespace(last_hidden_state=self.layer_norm(x))


def text_model():
    text = TextEncoder("bytes", None, 10, False, 4)
    del text.position
    text.backend = "mbart"
    text.encoder = ToyMBart().requires_grad_(False)
    text.pad_id = 0
    text.tokenize = lambda captions, ids: [[1, 2] for _ in captions]
    return text


def test_suffix_tuning_only_changes_suffix_and_starts_at_source_prediction():
    text = text_model().eval()
    frozen, _ = text(["sample"], torch.tensor([0]))
    text.unfreeze_last_layers(1)
    text.train()
    assert text.training and not text.encoder.training
    tuned, _ = text(["sample"], torch.tensor([0]))
    torch.testing.assert_close(tuned, frozen)
    tuned[..., 0].sum().backward()
    assert all(p.grad is not None for p in text.encoder.layers[-1].parameters())
    assert all(p.grad is None for p in text.encoder.layers[:-1].parameters())
    assert text.encoder.emb.weight.grad is None
    assert text.encoder.layer_norm.weight.grad is not None


def test_suffix_artifact_is_compact_and_strict():
    model = Method({}, None)
    model.device = torch.device("cpu")
    model.net = nn.Linear(4, 4)
    model.codec = nn.Identity()
    model.band_scale = None
    model.text = text_model()
    frozen = model._state()
    assert "text" not in frozen and "text_tail" not in frozen

    model.text.unfreeze_last_layers(1)
    model._restore(frozen, initialize_text_tail=True)
    saved = model._state()
    saved["text_tail"] = {name: value.clone() for name, value in saved["text_tail"].items()}
    assert set(saved["text_tail"]) == {
        "encoder.layers.2.weight", "encoder.layers.2.bias",
        "encoder.layer_norm.weight", "encoder.layer_norm.bias",
    }
    with torch.no_grad():
        model.text.encoder.layers[-1].weight.zero_()
    model._restore(saved)
    torch.testing.assert_close(model.text.encoder.layers[-1].weight,
                               saved["text_tail"]["encoder.layers.2.weight"])
    with pytest.raises(ValueError, match="text suffix"):
        model._restore(frozen)
    model.text = text_model()
    with pytest.raises(ValueError, match="encoder is frozen"):
        model._restore(saved)
