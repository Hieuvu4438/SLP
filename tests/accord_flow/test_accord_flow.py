"""Two readings in one network: each alone is a known method, and they meet only in the slow part."""

from pathlib import Path

import pytest
import torch
import yaml

import methods.accord_flow as folder
from methods.accord_flow.accord import RATE, accord, slower
from methods.accord_flow.method import options
from methods.accord_flow.model import AccordNetwork
from methods.accord_flow.train import parser
from methods.sign_residual_flow.model import SignAnchorFlow

TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)


def batch():
    text = torch.randint(0, 128, (2, 7))
    text_mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3]).bool()
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    return text, text_mask, torch.tensor([0, 2]), tok


def feel(x1, tok):
    return x1[..., :124] * tok[..., None]


def network(readings=("plan", "words")):
    net = AccordNetwork(9, readings=readings, qwen_config=TINY).eval()
    if net.mark is not None:
        torch.nn.init.normal_(net.mark)
        torch.nn.init.normal_(net.words_head[-1].weight, std=0.1)
    return net


def test_the_filter_keeps_what_is_slow_and_halves_the_power_at_the_border():
    n = 400
    tok = torch.ones(1, n, dtype=torch.bool)
    time = torch.arange(n) / RATE
    wave = lambda hz: torch.sin(2 * torch.pi * hz * time)[None, :, None]  # noqa: E731
    left = lambda hz: float(slower(wave(hz), tok, 1.0)[0, 50:-50].std() / wave(hz)[0, 50:-50].std())  # noqa: E731
    assert left(0.1) > 0.98 and left(1.0) == pytest.approx(0.5**0.5, abs=0.02) and left(3.0) < 0.1  # close to the highest rate of 3.125 Hz the sampled Gaussian lets a little more through


def test_padding_is_not_seen_and_a_constant_stays():
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    x = torch.randn(2, 12, 5)
    y = x.clone()
    y[1, 9:] = 100.0
    assert torch.allclose(slower(x, tok, 1.0), slower(y, tok, 1.0)) and not slower(y, tok, 1.0)[1, 9:].any()
    assert torch.allclose(slower(torch.ones(2, 12, 5), tok, 1.0), tok[..., None].float().expand(-1, -1, 5), atol=1e-6)


def test_readings_share_the_slow_part_and_keep_their_own_fast_part():
    tok = torch.ones(1, 60, dtype=torch.bool)
    a, b = torch.randn(1, 60, 4), torch.randn(1, 60, 4) + 3
    p, q = accord([a, b], tok, 1.0)
    assert torch.allclose(p - (a - slower(a, tok, 1.0)), slower((a + b) / 2, tok, 1.0), atol=1e-5)
    assert torch.allclose(q - (b - slower(b, tok, 1.0)), slower((a + b) / 2, tok, 1.0), atol=1e-5)
    p, q = accord([a, b], tok, None)
    assert torch.equal(p, q) and torch.allclose(p, (a + b) / 2)
    assert accord([a], tok, 1.0)[0] is a


@pytest.mark.parametrize("readings", [("plan",), ("plan", "words")])
def test_the_reading_plan_alone_is_the_reported_method(readings):
    torch.manual_seed(0)
    old, new = SignAnchorFlow(9, qwen_config=TINY, phases=6).eval(), network(readings)
    lost = new.load_state_dict(old.state_dict(), strict=False)
    assert not lost.unexpected_keys and all(k.startswith(("mark", "words_head")) for k in lost.missing_keys)
    text, mask, lang, tok = batch()
    base, noise, anchor = torch.randn(2, 12, 128) * tok[..., None], torch.randn(2, 12, 128), torch.randn(2, 12, 64) * tok[..., None]
    start = base + 0.3 * noise
    assert torch.equal(new.generate(text, mask, lang, tok, {"plan": start}, anchor, feel, base)["plan"], old.rollout(text, mask, lang, tok, start, anchor, feel, base=base))


def test_the_reading_words_begins_as_v23_and_plan_begins_at_the_prototypes():
    torch.manual_seed(0)
    old, new = SignAnchorFlow(0, qwen_config=TINY).eval(), AccordNetwork(9, qwen_config=TINY).eval()
    new.load_v23(dict(old.state_dict()) if "signs.weight" not in old.state_dict() else {k: v for k, v in old.state_dict().items() if k.split(".")[0] not in ("signs", "plan_sep", "length", "anchor", "anchor_norm")})
    text, mask, lang, tok = batch()
    noise, base = torch.randn(2, 12, 128), torch.randn(2, 12, 128) * tok[..., None]
    out = new.generate(text, mask, lang, tok, {"plan": base, "words": noise}, torch.zeros(2, 12, 64), feel, base, agree="never")
    assert torch.equal(out["words"], old.rollout(text, mask, lang, tok, noise, None, feel))
    assert torch.equal(out["plan"], base)


def test_readings_do_not_touch_each_other_unless_they_agree():
    torch.manual_seed(0)
    net, (text, mask, lang, tok) = network(), batch()
    base, noise, anchor = torch.randn(2, 12, 128) * tok[..., None], torch.randn(2, 12, 128), torch.randn(2, 12, 64) * tok[..., None]
    start = {"plan": base + 0.3 * noise, "words": noise}
    run = lambda s, **o: net.generate(text, mask, lang, tok, s, anchor, feel, base, **o)  # noqa: E731
    alone, apart = {r: run({r: s})[r] for r, s in start.items()}, run(start, agree="never")
    assert all(torch.equal(alone[r], apart[r]) for r in start)
    end, each = run(start, agree="end"), run(start)
    assert all(torch.allclose(x, y) for x, y in zip(end.values(), accord(list(alone.values()), tok, 1.0)))
    assert not torch.allclose(each["plan"], end["plan"]) and not each["plan"][1, 9:].any()


def test_config_names_only_known_options():
    c = yaml.safe_load((Path(folder.__file__).parent / "config.yaml").read_text())["method"]
    a = parser().parse_args(["csl", "model", "--plans", "x", "--out", "y", *options(c["train"])])
    assert list(a.readings) == ["plan", "words"] and not a.together and c["agree"] in ("each", "end", "never")


def test_plan_must_come_first():
    with pytest.raises(ValueError):
        AccordNetwork(9, readings=("words",), qwen_config=TINY)
