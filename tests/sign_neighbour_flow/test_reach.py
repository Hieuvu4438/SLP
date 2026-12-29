"""A sign may depend on its neighbours only: checked on the network itself, not on the mask."""
import pytest
import torch

from methods.sign_neighbour_flow.model import SignNetwork, layout, owners, windows

TINY = dict(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4, head_dim=8, max_position_embeddings=256)


def network(reach, seed=0):
    torch.manual_seed(seed)
    net = SignNetwork(20, qwen_config=TINY, phases=6, latent_dim=128, reach=reach).eval()
    for p in net.parameters():  # the heads start at zero, which would hide every dependence
        if p.requires_grad and p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)
    return net


def case(b=2, k=7, m=26):
    torch.manual_seed(1)
    text, sign = torch.randint(1, 50, (b, 5)), torch.randint(4, 20, (b, k))
    pieces, item = torch.randint(1, 50, (b, k, 2)), torch.ones(b, k, dtype=torch.bool)
    tok = torch.arange(m)[None] < torch.tensor([m, m - 6])[:b, None]
    item[1, 5:] = False
    return text, torch.ones_like(text, dtype=torch.bool), torch.zeros(b, dtype=torch.long), sign, pieces, item, tok


def draw(net, text, mask, lang, sign, pieces, item, tok, y, log_len):
    R = net.read(text, mask, lang, sign, pieces, item)
    a, e = layout(log_len, item, tok)
    own = owners(a, e, item, tok)[0]
    x = net.generate(text, mask, lang, tok, y, net.anchors(R["state"], a, e, item, tok), None, None, own=own)
    return x, own, R


@pytest.mark.parametrize("reach", [0, 1, 2])
def test_one_pass_sees_only_the_neighbours(reach):
    net = network(reach)
    text, mask, lang, sign, pieces, item, tok = case()
    y, log_len = torch.randn(2, tok.shape[1], 128), torch.randn(2, 7) * 0.2
    a, e = layout(log_len, item, tok)
    own = owners(a, e, item, tok)[0]

    def once(text, sign, pieces, y):
        anchor = net.anchors(net.read(text, mask, lang, sign, pieces, item)["state"], a, e, item, tok)
        return net.estimate(text, mask, lang, y, torch.full(tok.shape, 0.4), tok, anchor, own=own)

    with torch.no_grad():
        x = once(text, sign, pieces, y)
        far = 3  # the sign that changes, with its motion; and the sentence
        s2, p2, y2 = sign.clone(), pieces.clone(), y.clone()
        s2[:, far], p2[:, far] = 3, 7
        y2[own == far] += 1.0
        z = once((text + 3) % 49 + 1, s2, p2, y2)
    same = (x - z).abs().amax(-1) < 1e-5
    d = (own - far).abs()
    assert same[(d > reach) & tok].all()
    assert not same[(d == 0) & tok].any()
    if reach:
        assert not same[(d == 1) & tok].all()


def test_a_wide_reach_is_one_window():
    own, mask = torch.tensor([[0, 0, 1, 2, 2, 3]]), torch.ones(1, 6, dtype=torch.bool)
    b, k, at, keep, mine = windows(own, mask, 9)
    assert at.tolist() == [[0, 1, 2, 3, 4, 5]] and mine.all()
    b, k, at, keep, mine = windows(own, mask, 1)
    assert [at[i][keep[i]].tolist() for i in range(4)] == [[0, 1, 2], [0, 1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5]]
    assert [at[i][mine[i]].tolist() for i in range(4)] == [[0, 1], [2], [3, 4], [5]]


def test_every_place_is_made_once_and_time_is_told_by_the_sentence():
    text, mask, lang, sign, pieces, item, tok = case()
    y, log_len = torch.randn(2, tok.shape[1], 128), torch.randn(2, 7) * 0.2
    with torch.no_grad():
        near, wide = network(1), network(None)
        x, own, R = draw(near, text, mask, lang, sign, pieces, item, tok, y, log_len)
        _, _, W = draw(wide, text, mask, lang, sign, pieces, item, tok, y, log_len)
    assert torch.isfinite(x).all() and (x[tok].abs().sum(-1) > 0).all() and (x[~tok] == 0).all()
    assert torch.allclose(R["log_len"], W["log_len"]) and torch.allclose(R["units"], W["units"])
    assert sum(p.numel() for p in near.parameters()) == sum(p.numel() for p in wide.parameters())


def test_gradients_reach_all_parts():
    net = network(1).train()
    text, mask, lang, sign, pieces, item, tok = case()
    x, _, _ = draw(net, text, mask, lang, sign, pieces, item, tok, torch.randn(2, tok.shape[1], 128), torch.zeros(2, 7))
    x.square().mean().backward()
    assert net.signs.weight.grad.abs().sum() > 0 and net.motion_in[1].weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_a_sign_does_not_know_where_in_the_clip_it_stands():
    """the same three signs in the same time are made alike in the middle of a short and of a long clip"""
    net = network(1)
    dim = net.dim
    torch.manual_seed(3)
    core, base = torch.randn(1, 12, 128), torch.randn(1, 12, dim)
    out = []
    for before in (4, 12):  # whole groups of four tokens: the clock of a token hangs on its place in its group
        n = before + 12 + 4
        y, anchor = torch.randn(1, n, 128), torch.randn(1, n, dim)
        y[:, before : before + 12], anchor[:, before : before + 12] = core, base
        own = torch.cat([torch.zeros(before), torch.arange(1, 4).repeat_interleave(4), torch.full((4,), 4)]).long()[None]
        tok = torch.ones(1, n, dtype=torch.bool)
        with torch.no_grad():
            x = net.estimate(torch.randint(1, 50, (1, before)), torch.ones(1, before, dtype=torch.bool), torch.zeros(1, dtype=torch.long), y, torch.full((1, n), 0.4), tok, anchor, own=own)
        out.append(x[:, before + 4 : before + 8])
    assert torch.allclose(*out, atol=1e-5)
