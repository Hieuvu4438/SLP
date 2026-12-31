"""The network is the reported one; the crowd teaches the slow path and nothing else."""

from pathlib import Path

import pytest
import torch
import yaml

import methods.crowd_path_flow as folder
from methods.crowd_path_flow.method import options
from methods.crowd_path_flow.model import PathNetwork
from methods.crowd_path_flow.path import RATE, path
from methods.crowd_path_flow.sentences import key
from methods.crowd_path_flow.train import parser
from methods.sign_residual_flow.model import SignAnchorFlow

TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)


def test_the_path_keeps_what_is_slow_and_halves_the_power_at_the_border():
    n = 400
    tok, time = torch.ones(1, n, dtype=torch.bool), torch.arange(n) / RATE
    wave = lambda hz: torch.sin(2 * torch.pi * hz * time)[None, :, None]  # noqa: E731
    left = lambda hz: float(path(wave(hz), tok)[0, 50:-50].std() / wave(hz)[0, 50:-50].std())  # noqa: E731
    assert left(0.1) > 0.98 and left(1.0) == pytest.approx(0.5**0.5, abs=0.02) and left(3.0) < 0.1


def test_padding_is_not_seen_and_a_constant_stays():
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    x = torch.randn(2, 12, 5)
    y = x.clone()
    y[1, 9:] = 100.0
    assert torch.allclose(path(x, tok), path(y, tok)) and not path(y, tok)[1, 9:].any()
    assert torch.allclose(path(torch.ones(2, 12, 5), tok), tok[..., None].float().expand(-1, -1, 5), atol=1e-6)


def test_the_path_teaches_nothing_about_fast_movement():
    """a loss on the path hardly pulls at a wave of 3 Hz and pulls at one of 0.3 Hz"""
    tok, time = torch.ones(1, 100, dtype=torch.bool), torch.arange(100) / RATE

    def pull(hz):
        x = torch.sin(2 * torch.pi * hz * time)[None, :, None].requires_grad_()
        path(x, tok).square().sum().backward()
        return float(x.grad[0, 20:-20].norm())

    assert pull(3.0) < 0.03 * pull(0.3)


def test_the_network_is_the_reported_one():
    torch.manual_seed(0)
    old, new = SignAnchorFlow(9, qwen_config=TINY, phases=6).eval(), PathNetwork(9, qwen_config=TINY).eval()
    lost = new.load_state_dict(old.state_dict(), strict=False)
    assert not lost.unexpected_keys and not lost.missing_keys
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    text, mask, lang = torch.randint(0, 128, (2, 7)), torch.tensor([[1] * 7, [1] * 4 + [0] * 3]).bool(), torch.tensor([0, 2])
    base, anchor = torch.randn(2, 12, 128) * tok[..., None], torch.randn(2, 12, 64) * tok[..., None]
    start = base + 0.3 * torch.randn(2, 12, 128)
    feel = lambda x, t: x[..., :124] * t[..., None]  # noqa: E731
    assert torch.equal(new.generate(text, mask, lang, tok, start, anchor, feel, base), old.rollout(text, mask, lang, tok, start, anchor, feel, base=base))


def test_the_settings_are_options_of_the_training():
    cfg = yaml.safe_load((Path(folder.__path__[0]) / "config.yaml").read_text())["method"]
    a = parser().parse_args(["phoenix", "model", "--plans", "p.json", "--out", "x", *options(cfg["train"])])
    assert (a.aligned, a.rollout, tuple(a.batch), a.hz, a.all_of_it) == (3000, 1200, (32, 12), 1.0, False)


def test_the_same_letters_are_the_same_sentence():
    assert key("Am Tag  scheint die Sonne .") == key("am tag scheint die sonne") != key("am tag scheint sonne")
