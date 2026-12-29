"""The successor of the reported method: the flow computes the same as before; the regression has no noise and no ODE state."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import methods.sign_residual_refine as folder
from methods.sign_residual_flow.model import SignAnchorFlow
from methods.sign_residual_refine.method import options
from methods.sign_residual_refine.model import SignNetwork, layout, owners
from methods.sign_residual_refine.plans import SignBook, evidence_of_names
from methods.sign_residual_refine.train import hold_out, parser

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


def test_with_one_clock_no_place_of_the_frame_grid_is_special():
    torch.manual_seed(0)
    net = SignNetwork(9, qwen_config=TINY, phases=6, even=True).eval()
    text, mask, lang, tok = batch()
    base, noise = torch.randn(2, 12, 128) * tok[..., None], torch.randn(2, 12, 128)
    seen, estimate = [], net.estimate
    net.estimate = lambda text, text_mask, lang, y, t, *r: seen.append(t) or estimate(text, text_mask, lang, y, t, *r)
    net.generate(text, mask, lang, tok, base + 0.3 * noise, None, feel, base)
    assert len(seen) == 6 and all((t == t[:1, :1]).all() for t in seen) and [float(t[0, 0]) for t in seen] == sorted({float(t[0, 0]) for t in seen})
    net.estimate = estimate
    with torch.no_grad():
        net.scale_emb.weight[1:] += 5  # what the staggered clock tells the second and the later tokens
        a = net.generate(text, mask, lang, tok, base + 0.3 * noise, None, feel, base)
        net.scale_emb.weight[1:] -= 5
        assert torch.equal(a, net.generate(text, mask, lang, tok, base + 0.3 * noise, None, feel, base))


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


def test_all_clips_of_a_sentence_are_left_out_together():
    texts = [f"s{i % 40}" for i in range(200)]
    out = hold_out(texts, 30, np.random.default_rng(0))
    assert 30 <= len(out) < 36 and not {texts[i] for i in out} & {texts[i] for i in np.setdiff1d(np.arange(200), out)}


def test_the_evidence_of_a_name_is_its_mean_and_its_mean_where_it_is_signed():
    class Tok:
        tok_to_emb, pad_emb_id = {1: 1}, 0
        tokenizer = staticmethod(lambda *a, **k: {"input_ids": [1]})

    book = SignBook(["a", "b"], Tok())
    usual, signed = evidence_of_names(book, [[("a", 0, 1), ("b", 0, 1)], [("a", 0, 1)], [("b", 0, 1)]], [[4.0, 0.0], [0.0], None])
    a, b = book.index["a"], book.index["b"]
    assert usual[a] == 2 and usual[b] == 0 and signed[a] == 4 and signed[b] == 4  # b leans on the mean of all


def test_written_forms_and_clarity_reach_the_motion_and_a_calm_trunk_keeps_its_own():
    torch.manual_seed(0)
    net = SignNetwork(9, estimator="refine", steps=2, qwen_config=TINY, phases=6, writes=True, clarity=True).eval()
    for q in (net.form, net.form_clear, net.clear, net.anchor, net.out_head):
        torch.nn.init.normal_(q[-1].weight, std=0.1)
    assert net.proto is None
    text, mask, lang, tok = batch()
    sign, item = torch.tensor([[1, 5, 2], [1, 2, 0]]), torch.tensor([[1, 1, 1], [1, 1, 0]]).bool()
    piece, nan = torch.randint(0, 128, (2, 3, 4)), float("nan")
    r = net.read(text, mask, lang, sign, piece, item)
    at = layout(r["log_len"], item, tok)

    def told(z):
        z = None if z is None else torch.tensor([[nan, z, nan], [nan, nan, nan]])
        return net.anchors(r["state"], *at, item, tok, z), net.source(net.forms(sign, piece, z), *at, item, tok)

    (sure, src), (usual, low) = told(3.0), told(0.0)
    assert not torch.allclose(src[0], low[0]) and not torch.allclose(sure[0], usual[0]) and torch.allclose(src[1], low[1])
    mixed = torch.cat([low[..., :32], src[..., 32:]], -1)
    out = net.generate(text, mask, lang, tok, mixed, sure, None, mixed, 1, usual)
    alone = net.generate(text, mask, lang, tok, mixed, usual, None, mixed, 1)
    assert torch.allclose(out[..., :32], alone[..., :32], atol=1e-5) and not torch.allclose(out[0, :, 32:], alone[0, :, 32:], atol=1e-3)


def test_a_network_with_a_table_can_be_told_the_clarity_and_the_table_stays_as_it_is():
    torch.manual_seed(0)
    net = SignNetwork(9, estimator="flow", qwen_config=TINY, phases=6, clarity=True).eval()
    assert net.form is None and net.form_clear is None and net.proto is not None
    for q in (net.clear, net.anchor):
        torch.nn.init.normal_(q[-1].weight, std=0.1)
    text, mask, lang, tok = batch()
    sign, item = torch.tensor([[1, 5, 2], [1, 2, 0]]), torch.tensor([[1, 1, 1], [1, 1, 0]]).bool()
    piece = torch.randint(0, 128, (2, 3, 4))
    r = net.read(text, mask, lang, sign, piece, item)
    at = layout(r["log_len"], item, tok)
    a, b = (net.anchors(r["state"], *at, item, tok, torch.full((2, 3), z)) for z in (3.0, 0.0))
    assert not torch.allclose(a, b)
    assert torch.equal(net.forms(sign, piece, torch.full((2, 3), 3.0)), net.forms(sign, piece, None))
