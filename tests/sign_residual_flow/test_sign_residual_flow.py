"""The reported method: time line of the signs, prototypes, corrections, and the configuration that was tested."""

import numpy as np
import pytest
import torch

from methods.chereme_anchor_flow.flow_llm import CheremeAnchorFlowLLM
from methods.sign_residual_flow.model import SignAnchorFlow, layout, owners

TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)


def batch():
    text = torch.randint(0, 128, (2, 7))
    text_mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3]).bool()
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    return text, text_mask, torch.tensor([0, 2]), tok


def test_layout_fills_the_clip_and_owners_follow_the_borders():
    item = torch.tensor([[1, 1, 1], [1, 1, 0]]).bool()
    tok = torch.arange(8)[None] < torch.tensor([8, 6])[:, None]
    a, e = layout(torch.tensor([[2.0, 4.0, 2.0], [1.0, 2.0, 9.0]]).log(), item, tok)
    assert torch.allclose(e[0], torch.tensor([2.0, 6.0, 8.0])) and torch.allclose(e[1, :2], torch.tensor([2.0, 6.0]))
    own, place = owners(a, e, item, tok)
    assert own[0].tolist() == [0, 0, 1, 1, 1, 1, 2, 2] and own[1, :6].tolist() == [0, 0, 1, 1, 1, 1]
    assert place.isfinite().all()


def test_same_as_v23_without_plan_and_at_the_start_with_one():
    torch.manual_seed(0)
    old = CheremeAnchorFlowLLM(None, qwen_config_override=TINY, use_proprio_feedback=True, use_lexical_phase=True).eval()
    new = SignAnchorFlow(9, qwen_config=TINY).eval()
    new.load_v23(old.state_dict())
    old.lpa_in = None
    text, mask, lang, tok = batch()
    noise = torch.randn(2, 12, 128)
    y = old.sample(text, mask, lang, tok, steps=6, cfg_scale=1.0, noise=noise)
    assert torch.allclose(new.rollout(text, mask, lang, tok, noise), y, atol=2e-4)
    sign, item = torch.tensor([[1, 5, 2], [1, 2, 0]]), torch.tensor([[1, 1, 1], [1, 1, 0]]).bool()
    r = new.read(text, mask, lang, sign, torch.randint(0, 128, (2, 3, 4)), item)
    a = new.anchors(r["state"], *layout(r["log_len"], item, tok), item, tok)
    assert torch.allclose(new.rollout(text, mask, lang, tok, noise, a), y, atol=2e-4)


def test_padding_does_not_matter():
    torch.manual_seed(0)
    net = SignAnchorFlow(9, qwen_config=TINY).eval()
    torch.nn.init.normal_(net.anchor[-1].weight, std=0.1)
    text, mask, lang, tok = batch()
    sign, item, piece = torch.tensor([[1, 5, 2], [1, 2, 0]]), torch.tensor([[1, 1, 1], [1, 1, 0]]).bool(), torch.randint(0, 128, (2, 3, 4))
    noise = torch.randn(2, 12, 128)

    def run(i, n, t, k):
        r = net.read(text[i, :t], mask[i, :t], lang[i], sign[i, :k], piece[i, :k], item[i, :k])
        a = net.anchors(r["state"], *layout(r["log_len"], item[i, :k], tok[i, :n]), item[i, :k], tok[i, :n])
        return net.rollout(text[i, :t], mask[i, :t], lang[i], tok[i, :n], noise[i, :n], a)

    both = run(slice(None), 12, 7, 3)
    assert torch.allclose(both[1:, :9], run(slice(1, 2), 9, 4, 2), atol=2e-4)


def test_a_prototype_is_the_mean_of_the_other_uses_on_the_clock_of_the_sign():
    from methods.sign_residual_flow.plans import SignBook
    from methods.sign_residual_flow.prototypes import Uses

    class Tok:
        tok_to_emb, pad_emb_id = {1: 1}, 0
        tokenizer = staticmethod(lambda *a, **k: {"input_ids": [1]})

    # the same movement 0 -> 1, once in 6 and once in 12 tokens, and a third use that is flat
    ramp = lambda n: ((torch.arange(n) + 0.5) / n)[:, None].expand(-1, 2)
    book = SignBook(["a"], Tok())
    U = Uses([ramp(6), ramp(12), torch.zeros(6, 2)], [[("a", 0.0, 1.0)]] * 3, book, phases=6)
    assert torch.allclose(U.use[0], U.use[1], atol=1e-5) and U.n[3] == 3
    sign = book.batch([["a"]] * 2)["sign"]
    p = U.without([0, 2], sign)
    assert torch.allclose(p[0, 1], ramp(6) / 3, atol=1e-5) and torch.allclose(p[1, 1], 2 * ramp(6) / 3, atol=1e-5)
    # laid out on 6 tokens it is the movement again
    net = SignAnchorFlow(4, qwen_config=TINY, phases=6, latent_dim=2)
    item, tok = torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 6, dtype=torch.bool)
    assert torch.allclose(net.source(p[1:, 1:2], torch.zeros(1, 1), torch.full((1, 1), 6.0), item, tok)[0], 2 * ramp(6) / 3, atol=1e-5)


def test_a_residual_network_starts_at_the_prototypes():
    net = SignAnchorFlow(4, qwen_config=TINY, phases=6, latent_dim=128).eval()
    torch.nn.init.zeros_(net.out_head[-1].weight)
    torch.nn.init.zeros_(net.out_head[-1].bias)
    text, text_mask, lang, tok = batch()
    base = torch.randn(2, 12, 128) * tok[..., None]
    out = net.rollout(text, text_mask, lang, tok, base + 0.3 * torch.randn_like(base), base=base)
    assert torch.allclose(out, base)


def test_the_method_hands_over_the_plan_of_every_sentence_and_the_length_factor(tmp_path):
    from types import SimpleNamespace

    from methods.sign_residual_flow.method import Method

    m, seen = Method.__new__(Method), {}
    m.hparams, m.ctx, m.plans = dict(batch_size=2, stretch=dict(csl=1.1, phoenix=2.0)), SimpleNamespace(ckpt_dir=tmp_path / "checkpoints"), {"a/1": ["x"], "b": ["y", "z"]}

    def generator(inputs, plans, batch, stretch):
        seen.update(plans=plans, stretch=stretch)
        return [np.full((4, 133), k, np.float32) for k in range(len(inputs))]

    m.cfg = dict(data=dict(source="csl"))
    m.generator = generator
    out = m.predict([dict(name="b", text=""), dict(name="a/1", text="")])
    assert seen == dict(plans=[["y", "z"], ["x"]], stretch=1.1)
    kept = np.load(tmp_path / "predictions.npz")
    assert (kept["a__1"] == out[1]).all() and (kept["b"] == out[0]).all()
    with pytest.raises(KeyError):
        m.predict([dict(name="c", text="")])


def test_the_defaults_are_the_options_of_the_reported_networks():
    from pathlib import Path

    import yaml

    import methods.sign_residual_flow as folder
    from methods.sign_residual_flow.method import options
    from methods.sign_residual_flow.train import parser

    hp = yaml.safe_load((Path(folder.__file__).parent / "config.yaml").read_text())["method"]
    a = vars(parser().parse_args(["csl", "x", *options(hp["train"])]))
    # as stored in the three checkpoints; `cascade`, `split` and `draft_dtw` came later and are off
    told = dict(aligned=3000, rollout=1200, init=None, start=None, batch=[32, 12], lr=[9e-05, 0.0003], flow=0.3, envelope=0.12, unseen=0.5, direct=0.0, signers=False, sign_levels=False,
                phases=6, spread=0.3, feel_prototype=False, residual=True, hide_signer=0.3, least=5, memory=20, save_aligned=False, seed=0, cascade=None, split=False, draft_dtw=0.0)
    assert {k: list(a[k]) if k in ("batch", "lr") else a[k] for k in told} == told and tuple(a["long"]) == (45, 30)
    assert hp["stretch"] == dict(phoenix=1.0, csl=1.092, how2sign=1.058)
