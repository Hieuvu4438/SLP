"""With nothing hidden it is the reported method, with everything hidden it is V23, and a hidden sign gives nothing away."""

from pathlib import Path

import pytest
import torch
import yaml

import methods.hidden_plan_flow as folder
from methods.hidden_plan_flow.method import options
from methods.hidden_plan_flow.model import HiddenPlanNetwork
from methods.hidden_plan_flow.train import parser
from methods.sign_residual_flow.model import SignAnchorFlow

TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)
PLANNED = ("signs", "plan_sep", "length", "anchor", "anchor_norm")


@pytest.fixture
def batch():
    torch.manual_seed(0)
    tok = torch.arange(12)[None] < torch.tensor([12, 9])[:, None]
    w = tok[..., None]
    return dict(text=torch.randint(0, 128, (2, 7)), text_mask=torch.tensor([[1] * 7, [1] * 4 + [0] * 3]).bool(), lang=torch.tensor([0, 2]), tok=tok), torch.randn(2, 12, 128) * w, torch.randn(2, 12, 128), torch.randn(2, 12, 64) * w


def feel(x1, tok):
    return x1[..., :124] * tok[..., None]


def network():
    net = HiddenPlanNetwork(9, qwen_config=TINY).eval()
    torch.nn.init.normal_(net.mark)
    torch.nn.init.normal_(net.words_head[-1].weight, std=0.1)
    return net


def test_with_the_whole_plan_it_is_the_reported_method(batch):
    x, base, noise, anchor = batch
    old, new = SignAnchorFlow(9, qwen_config=TINY, phases=6).eval(), network()
    lost = new.load_state_dict(old.state_dict(), strict=False)
    assert not lost.unexpected_keys and all(k.startswith(("mark", "words_head")) for k in lost.missing_keys)
    start, seen = base + 0.3 * noise, torch.ones(2, 12, dtype=torch.bool)
    want = old.rollout(*x.values(), start, anchor, feel, base=base)
    assert torch.equal(new.generate(**x, start=start, anchor=anchor, base=base, feel=feel), want)
    assert torch.equal(new.generate(**x, start=start, anchor=anchor, base=base, told=seen, moulded=seen, feel=feel), want)


def test_without_any_plan_it_begins_as_v23(batch):
    x, base, noise, anchor = batch
    old, new = SignAnchorFlow(0, qwen_config=TINY).eval(), HiddenPlanNetwork(9, qwen_config=TINY).eval()
    new.load_v23({k: v for k, v in old.state_dict().items() if k.split(".")[0] not in PLANNED})
    none = torch.zeros(2, 12, dtype=torch.bool)
    assert torch.equal(new.generate(**x, start=noise, anchor=anchor, base=base, told=none, moulded=none, feel=feel), old.rollout(*x.values(), noise, None, feel))
    assert torch.equal(new.generate(**x, start=base, anchor=torch.zeros_like(anchor), base=base, feel=feel), base)  # and with the plan at the prototypes


def test_a_hidden_token_gives_nothing_away(batch):
    x, base, noise, anchor = batch
    net, seen = network(), torch.ones(2, 12, dtype=torch.bool)
    seen[:, 3:7] = False
    start = torch.where(seen[..., None], base + 0.3 * noise, noise)
    run = lambda a, b: net.generate(**x, start=start, anchor=a, base=b, told=seen, moulded=seen, feel=feel)  # noqa: E731
    other = lambda q: torch.where(seen[..., None], q, torch.randn_like(q))  # noqa: E731
    assert torch.equal(run(anchor, base), run(other(anchor), other(base)))
    assert not torch.allclose(run(anchor, base), run(anchor.flip(1), base))


def test_config_names_only_known_options():
    c = yaml.safe_load((Path(folder.__file__).parent / "config.yaml").read_text())["method"]
    a = parser().parse_args(["csl", "model", "--plans", "x", "--out", "y", *options(c["train"])])
    assert (a.hide, a.share, a.keeps) == ("clip", 0.5, "nothing") and tuple(a.batch) == (32, 12) and c["hide"] is None
