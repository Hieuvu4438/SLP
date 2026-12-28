"""The successor of the reported method: the flow computes the same as before; the regression has no noise and no ODE state."""

from pathlib import Path

import pytest
import torch
import yaml

import methods.sign_residual_refine as folder
from methods.sign_residual_flow.model import SignAnchorFlow
from methods.sign_residual_refine.method import options
from methods.sign_residual_refine.model import SignNetwork, layout, owners
from methods.sign_residual_refine.train import parser

TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)


def batch():
    text = torch.randint(0, 128, (2, 7))
    text_mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3]).bool()
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    return text, text_mask, torch.tensor([0, 2]), tok


def feel(x1, tok):
    return x1[..., :124] * tok[..., None]


def test_layout_fills_the_clip_and_owners_follow_the_borders():
    item = torch.tensor([[1, 1, 1], [1, 1, 0]]).bool()
    tok = torch.arange(8)[None] < torch.tensor([8, 6])[:, None]
    a, e = layout(torch.tensor([[2.0, 4.0, 2.0], [1.0, 2.0, 9.0]]).log(), item, tok)
    own, place = owners(a, e, item, tok)
    assert own[0].tolist() == [0, 0, 1, 1, 1, 1, 2, 2] and own[1, :6].tolist() == [0, 0, 1, 1, 1, 1] and place.isfinite().all()


def test_the_flow_is_that_of_the_reported_method():
    torch.manual_seed(0)
    old = SignAnchorFlow(9, qwen_config=TINY, phases=6).eval()
    new = SignNetwork(9, qwen_config=TINY, phases=6).eval()
    assert not any(new.load_state_dict(old.state_dict()))
    text, mask, lang, tok = batch()
    base, noise, anchor = torch.randn(2, 12, 128) * tok[..., None], torch.randn(2, 12, 128), torch.randn(2, 12, 64) * tok[..., None]
    start = base + 0.3 * noise
    assert torch.equal(new.generate(text, mask, lang, tok, start, anchor, feel, base), old.rollout(text, mask, lang, tok, start, anchor, feel, base=base))


@pytest.mark.parametrize("estimator, passes", [("once", 1), ("refine", 4)])
def test_a_regression_sees_only_the_prototypes_and_the_body_of_its_last_estimate(estimator, passes):
    torch.manual_seed(0)
    net = SignNetwork(9, estimator=estimator, steps=4, qwen_config=TINY, phases=6).eval()
    text, mask, lang, tok = batch()
    base = torch.randn(2, 12, 128) * tok[..., None]
    seen, estimate = [], net.estimate
    net.estimate = lambda text, text_mask, lang, y, t, *r: seen.append((y, t, r[2])) or estimate(text, text_mask, lang, y, t, *r)
    out = net.generate(text, mask, lang, tok, base, None, feel, base)
    assert len(seen) == passes and all(torch.equal(y, base) for y, _, _ in seen)
    assert [t.unique().tolist() for _, t, _ in seen] == [[k / passes] for k in range(passes)]
    assert seen[0][2] is None and all(b is not None for _, _, b in seen[1:]) and not out[1, 9:].any()


def test_a_regression_learns_from_the_last_pass_and_can_stop_early():
    torch.manual_seed(0)
    net = SignNetwork(9, estimator="refine", steps=4, qwen_config=TINY, phases=6).eval()
    text, mask, lang, tok = batch()
    base = torch.randn(2, 12, 128) * tok[..., None]
    with_gradient, estimate = [], net.estimate
    net.estimate = lambda *q: with_gradient.append(torch.is_grad_enabled()) or estimate(*q)
    out = net.generate(text, mask, lang, tok, base, None, feel, base, 3)
    assert with_gradient == [False, False, True] and out.requires_grad
    assert not torch.allclose(out, net.generate(text, mask, lang, tok, base, None, feel, base))


def test_padding_does_not_matter_and_a_new_network_returns_the_prototypes():
    torch.manual_seed(0)
    net = SignNetwork(9, estimator="refine", steps=3, qwen_config=TINY, phases=6).eval()
    text, mask, lang, tok = batch()
    base = torch.randn(2, 12, 128) * tok[..., None]
    both = net.generate(text, mask, lang, tok, base, None, feel, base)
    alone = net.generate(text[1:, :4], mask[1:, :4], lang[1:], tok[1:, :9], base[1:, :9], None, feel, base[1:, :9])
    assert torch.allclose(both[1:, :9], alone, atol=2e-4)
    torch.nn.init.zeros_(net.out_head[-1].weight)
    torch.nn.init.zeros_(net.out_head[-1].bias)
    assert torch.allclose(net.generate(text, mask, lang, tok, base, None, feel, base), base)


def test_the_configuration_is_understood_and_starts_from_the_reported_one():
    from methods.sign_residual_flow.train import parser as reported

    hp = yaml.safe_load((Path(folder.__file__).parent / "config.yaml").read_text())["method"]
    a = vars(parser().parse_args(["csl", "x", "--plans", "p", "--out", "o", *options(hp["train"])]))
    old = yaml.safe_load(Path("methods/sign_residual_flow/config.yaml").read_text())["method"]
    b = vars(reported().parse_args(["csl", "x", *options(old["train"])]))
    same = ("aligned", "rollout", "batch", "lr", "envelope", "unseen", "phases", "spread", "least", "long", "seed", "init")
    assert {k: a[k] for k in same} == {k: b[k] for k in same} and a["aligned_weight"] == b["flow"] and a["estimator"] == "flow" and not a["absolute"]
    assert hp["stretch"] == old["stretch"] and hp["plans"] == old["plans"]
