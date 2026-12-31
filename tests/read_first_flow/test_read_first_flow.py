"""The lower layers see nothing of the plan, and before it has learned anything the network is V23."""

from pathlib import Path

import pytest
import torch
import yaml

import methods.read_first_flow as folder
from methods.read_first_flow.method import options
from methods.read_first_flow.model import ReadFirstNetwork
from methods.read_first_flow.train import parser
from methods.sign_residual_flow.model import SignAnchorFlow

TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)
PLANNED = ("signs", "plan_sep", "length", "anchor", "anchor_norm")


@pytest.fixture
def batch():
    torch.manual_seed(0)
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    w = tok[..., None]
    return dict(text=torch.randint(0, 128, (2, 7)), text_mask=torch.tensor([[1] * 7, [1] * 4 + [0] * 3]).bool(), lang=torch.tensor([0, 2]), tok=tok), torch.randn(2, 12, 128) * w, torch.randn(2, 12, 128) * w, torch.randn(2, 12, 64) * w


def feel(x1, tok):
    return x1[..., :124] * tok[..., None]


def network(enter=2, tell=2):
    net = ReadFirstNetwork(9, qwen_config=TINY, enter=enter, tell=tell).eval()
    for q in (net.mould, net.early_head[-1], net.early_mod[-1], net.out_head[-1]):
        torch.nn.init.normal_(q.weight, std=0.1)
    return net


def test_it_begins_as_v23(batch):
    x, base, noise, anchor = batch
    old, new = SignAnchorFlow(0, qwen_config=TINY).eval(), ReadFirstNetwork(9, qwen_config=TINY, enter=2, tell=2).eval()
    new.load_v23({k: v for k, v in old.state_dict().items() if k.split(".")[0] not in PLANNED})
    assert torch.equal(new.generate(**x, start=noise, anchor=0 * anchor, base=base, feel=feel), base)  # the last layer changes nothing about the prototypes yet
    new.out_head.load_state_dict(old.out_head.state_dict())
    assert torch.allclose(new.generate(**x, start=noise, anchor=0 * anchor, base=0 * base, feel=feel), old.rollout(*x.values(), noise, None, feel), atol=1e-6)


def test_the_lower_layers_see_nothing_of_the_plan(batch):
    x, base, noise, anchor = batch
    t = torch.full((2, 12), 0.3)
    run = lambda net, a, b: net.estimate(x["text"], x["text_mask"], x["lang"], noise, t, x["tok"], a, b)  # noqa: E731
    net = network()
    (e, z), (f, u), (g, v) = run(net, anchor, base), run(net, anchor.flip(1), base), run(net, anchor, base.flip(1))
    assert torch.equal(e, f) and torch.equal(e, g) and not torch.allclose(z, u) and not torch.allclose(z, v)
    net = network(enter=0)  # the control: the plan is there from the start
    assert not torch.allclose(run(net, anchor, base)[0], run(net, anchor.flip(1), base)[0])


def test_the_sentence_reaches_both(batch):
    x, base, noise, anchor = batch
    net, t = network(), torch.zeros(2, 12)
    other = (x["text"] + 1) % 128
    a, b = (net.estimate(q, x["text_mask"], x["lang"], noise, t, x["tok"], anchor, base) for q in (x["text"], other))
    assert not torch.allclose(a[0], b[0]) and not torch.allclose(a[1], b[1])


def test_padding_does_not_matter(batch):
    x, base, noise, anchor = batch
    net = network()
    whole = net.generate(**x, start=noise, anchor=anchor, base=base, feel=feel)[1, :9]
    alone = net.generate(x["text"][1:, :4], x["text_mask"][1:, :4], x["lang"][1:], x["tok"][1:, :9], noise[1:, :9], anchor[1:, :9], base[1:, :9], feel)[0]
    assert torch.allclose(whole, alone, atol=1e-4)


def test_config_names_only_known_options():
    c = yaml.safe_load((Path(folder.__file__).parent / "config.yaml").read_text())["method"]
    a = parser().parse_args(["csl", "model", "--plans", "x", "--out", "y", *options(c["train"])])
    assert (a.enter, a.tell, a.early) == (16, 16, 1.0) and tuple(a.batch) == (32, 12) and c["hide"] is None
