"""Sign anchors: the time line of a plan, and V23's network when no plan is given."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from methods.articulator_flow.model import SignAnchorFlow, layout, loosen, owners
from methods.chereme_anchor_flow.flow_llm import CheremeAnchorFlowLLM
from slp.planning import SignPlanner, content_words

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


def test_a_crowd_of_equal_signers_moves_like_one_of_them():
    torch.manual_seed(0)
    net = SignAnchorFlow(9, signers=3, qwen_config=TINY).eval()
    text, mask, lang, tok = batch()
    noise = torch.randn(2, 12, 128)
    one = net.rollout(text, mask, lang, tok, noise)
    many = [q.repeat_interleave(3, 0) for q in (text, mask, lang, tok, noise)]
    who = torch.tensor([1, 2, 3] * 2)
    assert torch.allclose(net.rollout(*many, who=who, crowd=3)[::3], one, atol=2e-4)  # signers start without an effect
    torch.nn.init.normal_(net.who.weight)
    y = net.rollout(*many, who=who, crowd=3)
    assert torch.allclose(y[0], y[2]) and not torch.allclose(y[::3], one, atol=1e-2)


def test_the_flow_starts_from_the_mean_draft_of_the_signers():
    from methods.articulator_flow.cascade import CascadeFlow, over_signers

    torch.manual_seed(0)
    net = CascadeFlow(9, signers=3, qwen_config=TINY, latent_dim=128, width=48, depth=2).eval()
    text, mask, lang, tok = batch()
    noise, seen, share = torch.randn(2, 12, 128), lambda x, m: x[..., :124] * 0.1, torch.tensor([0.5, 0.3, 0.2])
    many = [q.repeat_interleave(3, 0) for q in (text, mask, lang, tok, noise)]
    who = torch.tensor([1, 2, 3] * 2)
    for q in (*net.out_head[-1].parameters(), *(p for f in net.articulators.leave for p in f.parameters())):
        q.data.normal_(0, 0.05)
    one = net.rollout(text, mask, lang, tok, noise, feel=seen)
    assert torch.allclose(net.rollout(*many, feel=seen, who=who, share=share), one, atol=2e-4)  # signers start without an effect
    torch.nn.init.normal_(net.who.weight)
    y, draft = net.rollout(*many, feel=seen, who=who, share=share, both=True)
    each = [net.draft(text, mask, lang, tok, who=torch.full((2,), k))[1] for k in (1, 2, 3)]
    assert torch.allclose(draft, sum(s * d for s, d in zip(share, each)) * tok[..., None], atol=1e-4) and y.shape == one.shape
    assert not torch.allclose(y, one, atol=1e-2) and torch.allclose(over_signers(torch.arange(6.0), share), torch.tensor([0.7, 3.7]))


def test_direct_loss_sees_place_and_movement_but_not_padding():
    from methods.articulator_flow.losses import direct_loss

    shape = dict(body=(12, 3), landmarks=(7, 3), palm_rot=(2, 3, 3), lhand=(21, 3), rhand=(21, 3), lhand_c=(21, 3), rhand_c=(21, 3), face=(13,))
    ref = {k: torch.randn(1, 6, *v) * 0.1 for k, v in shape.items()}
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]]).bool()
    padded = {k: torch.cat([v[:, :4], v[:, 4:] + 9], 1) for k, v in ref.items()}
    assert direct_loss(padded, ref, mask) < 0.02
    moved = ref | dict(body=ref["body"] + 0.05)
    shaken = ref | dict(body=ref["body"] + 0.05 * torch.tensor([1.0, -1.0] * 3)[None, :, None, None])
    assert direct_loss(ref, ref, mask) < direct_loss(moved, ref, mask) < direct_loss(shaken, ref, mask)


def test_every_sign_has_one_token_that_settles_first():
    from methods.articulator_flow.model import sign_levels

    item, tok = torch.ones(1, 3, dtype=torch.bool), torch.ones(1, 10, dtype=torch.bool)
    level = sign_levels(torch.tensor([[0.0, 1.0, 6.0]]), torch.tensor([[1.0, 6.0, 10.0]]), item, tok)[0].tolist()
    assert level[0] == 0 and level[1:6] == [2, 1, 0, 1, 2]
    assert level[6:].count(0) == 1 and level[6] == level[9] == 2


class Tok:
    tok_to_emb, pad_emb_id = {1: 1}, 0
    tokenizer = staticmethod(lambda *a, **k: {"input_ids": [1]})


def test_a_prototype_is_the_mean_of_the_other_uses_on_the_clock_of_the_sign():
    from methods.articulator_flow.plans import SignBook
    from methods.articulator_flow.prototypes import Uses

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


def test_sure_uses_make_the_prototype_and_a_clip_still_does_not_see_itself():
    from methods.articulator_flow.plans import SignBook
    from methods.articulator_flow.prototypes import Uses

    book = SignBook(["a"], Tok())
    ys, plans = [torch.full((6, 2), v) for v in (1.0, 2.0, 9.0)], [[("a", 0.0, 1.0)]] * 3
    even, plain = Uses(ys, plans, book, 6, [[2.0]] * 3), Uses(ys, plans, book, 6)
    assert torch.allclose(even.mean(), plain.mean(), atol=1e-4)
    U = Uses(ys, plans, book, 6, [[3.0], [3.0], [-1.0]])
    a = book.index["a"]
    assert torch.allclose(U.mean()[a], torch.tensor(4.5 / 4), atol=1e-2)  # the unsure 9 hardly counts; 3 uses + one at 0
    alone = U.without([0], torch.tensor([[a]]))[0, 0]
    assert torch.allclose(alone, torch.tensor(3.0 / 2.5), atol=1e-2)  # 1.5 uses of the 2 are left


def test_evidence_changes_only_the_tokens_of_its_sign_and_nothing_before_training():
    plain, net = SignAnchorFlow(9, qwen_config=TINY).eval(), SignAnchorFlow(9, qwen_config=TINY, surety=True).eval()
    net.load_state_dict(plain.state_dict(), strict=False)
    state, item, tok = torch.randn(1, 3, 64), torch.ones(1, 3, dtype=torch.bool), torch.ones(1, 6, dtype=torch.bool)
    torch.nn.init.normal_(net.anchor[-1].weight)
    plain.anchor.load_state_dict(net.anchor.state_dict())
    a, e, nan = torch.tensor([[0.0, 2.0, 4.0]]), torch.tensor([[2.0, 4.0, 6.0]]), float("nan")
    told = lambda *z: net.anchors(state, a, e, item, tok, torch.tensor([z]))
    old = plain.anchors(state, a, e, item, tok)
    assert torch.allclose(told(nan, 3.0, nan), old)  # starts at zero
    torch.nn.init.normal_(net.sure[-1].weight)
    d = (told(nan, 3.0, nan) - told(nan, -1.0, nan)).abs().amax(-1)[0]
    assert (d[2:4] > 1e-3).all() and (d[[0, 1, 4, 5]] == 0).all()
    assert not torch.allclose(told(nan, nan, nan), told(0.0, 0.0, 0.0))  # not known is not the same as a z of 0


def test_calm_anchors_change_the_trunk():
    net = SignAnchorFlow(9, qwen_config=TINY).eval()
    text, mask, lang, tok = torch.randint(1, 100, (1, 5)), torch.ones(1, 5, dtype=torch.bool), torch.zeros(1, dtype=torch.long), torch.ones(1, 8, dtype=torch.bool)
    noise, high, low = torch.randn(1, 8, 128), torch.randn(1, 8, 64), torch.randn(1, 8, 64)
    run = lambda *q, **k: net.rollout(text, mask, lang, tok, noise, *q, **k)
    same = run(high, calm=high)
    assert torch.allclose(same, run(high), atol=1e-5)
    assert (run(high, calm=low) - same)[..., :32].abs().max() > 1e-4


def test_a_residual_network_starts_at_the_prototypes():
    net = SignAnchorFlow(4, qwen_config=TINY, phases=6, latent_dim=128).eval()
    torch.nn.init.zeros_(net.out_head[-1].weight)
    torch.nn.init.zeros_(net.out_head[-1].bias)
    text, text_mask, lang, tok = batch()
    base = torch.randn(2, 12, 128) * tok[..., None]
    out = net.rollout(text, text_mask, lang, tok, base + 0.3 * torch.randn_like(base), base=base)
    assert torch.allclose(out, base)


def test_the_cascade_starts_at_the_draft_and_ignores_padding():
    from methods.articulator_flow.cascade import CascadeFlow

    torch.manual_seed(0)
    net = CascadeFlow(4, qwen_config=TINY, latent_dim=128, width=48, depth=2).eval()
    text, text_mask, lang, tok = batch()
    feel = lambda x, m: x[..., :124] * m[..., None]
    noise = torch.randn(2, 12, 128)
    assert torch.allclose(net.rollout(text, text_mask, lang, tok, noise, feel=feel), net.draft(text, text_mask, lang, tok)[1])
    for q in net.articulators.parameters():  # any weights
        torch.nn.init.normal_(q, std=0.05) if q.dim() > 1 else None
    both = net.rollout(text, text_mask, lang, tok, noise, feel=feel)
    alone = net.rollout(text[1:, :4], text_mask[1:, :4], lang[1:], tok[1:, :9], noise[1:, :9], feel=feel)
    assert not torch.allclose(both, net.draft(text, text_mask, lang, tok)[1], atol=1e-3)
    assert torch.allclose(both[1, :9], alone[0], atol=1e-4) and not both[1, 9:].any()
    both.square().sum().backward()
    assert all(q.grad is not None for n, q in net.articulators.named_parameters())


def test_the_method_hands_over_the_plan_of_every_sentence_and_the_length_factor(tmp_path):
    from types import SimpleNamespace

    from methods.articulator_flow.method import Method

    m, seen = Method.__new__(Method), {}
    m.hparams, m.ctx, m.plans = dict(batch_size=2, stretch=1.1, clear="usual", calm=False), SimpleNamespace(ckpt_dir=tmp_path / "checkpoints"), {"a/1": ["x"], "b": ["y", "z"]}

    def generator(inputs, plans, batch, stretch, sure, calm):
        seen.update(plans=plans, stretch=stretch, sure=sure, calm=calm)
        return [np.full((4, 133), k, np.float32) for k in range(len(inputs))]

    m.generator = generator
    out = m.predict([dict(name="b", text=""), dict(name="a/1", text="")])
    assert seen == dict(plans=[["y", "z"], ["x"]], stretch=1.1, sure="usual", calm=False)
    kept = np.load(tmp_path / "predictions.npz")
    assert (kept["a__1"] == out[1]).all() and (kept["b"] == out[0]).all()
    with pytest.raises(KeyError):
        m.predict([dict(name="c", text="")])
    SignPlanner("en_XX", "cpu", "words").save(tmp_path / "plans")  # a folder with a planner: the new sentence is planned from its text
    m.planner = str(tmp_path / "plans")
    m.predict([dict(name="c", text="The dog sleeps."), dict(name="b", text="")])
    assert seen["plans"][0] == content_words("The dog sleeps.", "en_XX") != [] and seen["plans"][1] == ["y", "z"]


def test_the_method_learns_the_transport_from_what_its_network_is_asked_in_use(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from methods.articulator_flow import method

    m, seen = method.Method.__new__(method.Method), {}
    m.cfg, m.ctx = dict(data=dict(source="phoenix")), SimpleNamespace(ckpt_dir=tmp_path, seed=3, logger=SimpleNamespace(info=lambda s: None))
    m.hparams = dict(plans=str(tmp_path / "{corpus}.json"), evidence=None, more_plans=None, trained=None, clear="signed", calm=False, train=dict(passes=[5, 3]), transport=dict(steps=7, hold=True))
    (tmp_path / "phoenix.json").write_text('{"val": [["x"]]}')

    def network(a):
        seen["train"] = (a.corpus, a.passes, a.seed)
        (tmp_path / "model.pt").write_text("network")
        return tmp_path / "model.pt"

    def transport(path, **how):
        seen["transport"] = how
        (tmp_path / "model_carried.pt").write_text(path.read_text() + " + transport")
        return tmp_path / "model_carried.pt"

    monkeypatch.setattr(method, "train_network", network)
    monkeypatch.setattr(method, "fit_transport", transport)
    m.fit(None, SimpleNamespace(inputs=[dict(name="a", text="")]))
    assert seen["train"] == ("phoenix", [5.0, 3.0], 3) and seen["transport"] == dict(corpus="phoenix", ask="signed", calm=False, seed=3, steps=7, hold=True)
    assert m.path.read_text() == "network + transport" and not (tmp_path / "model.pt").exists()  # the network is in the second file
    m.hparams["transport"] = None
    m.fit(None, SimpleNamespace(inputs=[dict(name="a", text="")]))
    assert m.path == tmp_path / "model.pt"


def test_the_default_configuration_is_the_whole_recipe_and_every_option_exists():
    import inspect
    from pathlib import Path

    import yaml

    from methods.articulator_flow import method, transport
    from methods.articulator_flow.train import parser

    hp = yaml.safe_load((Path(method.__file__).parent / "config.yaml").read_text())["method"]
    a = parser().parse_args(["csl", "model", "--plans", "p.json", "--evidence", "e.json", *method.options(hp["train"])])
    assert (a.cascade, a.writes, a.residual, a.loss, a.keep_best) == ("draft", True, True, "shape", True)
    assert a.speed == 0 and a.passes == [5, 3] and 0 < a.watch_every < 1
    known = {*inspect.signature(transport.fit).parameters, *inspect.signature(transport.learn).parameters}
    assert set(hp["transport"]) <= known and hp["clear"] == "signed" and hp["stretch"] == 1
    wanted = {"trained", "plans", "evidence", "more_plans", "clear", "calm", "batch_size", "stretch", "train", "transport"}
    assert set(hp) == wanted  # nothing that `method.py` does not read, and nothing that it reads is missing


def test_a_gap_leads_from_the_core_before_to_the_core_after():
    from methods.articulator_flow.prototypes import bridge

    gap, sign = 5, torch.tensor([[1, 3, 5, 4, 2], [1, 3, 2, 0, 0]])
    proto = torch.randn(2, 5, 6, 8)
    out = bridge(proto, sign, gap)
    keep = sign != gap
    assert torch.equal(out[keep], proto[keep])
    a, b = proto[0, 1, -1], proto[0, 3, 0]
    assert torch.allclose(out[0, 2, 0], torch.lerp(a, b, torch.tensor(0.5 / 6))) and torch.allclose(out[0, 2, -1], torch.lerp(a, b, torch.tensor(5.5 / 6)))
    assert bridge(proto, sign, None) is proto


def test_the_protocol_loss_is_the_error_of_the_benchmark():
    from methods.articulator_flow.losses import protocol_loss
    from slp.evaluation.metrics import dtw_cost, pairwise_part_cost

    torch.manual_seed(0)
    n, mask = [9, 6], torch.zeros(2, 9, dtype=torch.bool)
    for b, k in enumerate(n):
        mask[b, :k] = True
    make = lambda: {k: (lambda x: x - x[:, :, :1])(torch.randn(2, 9, j, 3).cumsum(1) * 0.05) for k, j in (("body", 12), ("lhand", 21), ("rhand", 21))}
    p, r = make(), make()
    p["body"].requires_grad_(True)
    want = sum(w * dtw_cost(pairwise_part_cost(p[k][b, :m].detach(), r[k][b, :m], None, "root"))[0] for b, m in enumerate(n) for k, w in (("body", 1.0), ("lhand", 0.5), ("rhand", 0.5)))
    got = protocol_loss(p, r, mask)
    assert abs(float(got) * sum(n) * 0.10 - want) < 1e-3 * want
    got.backward()
    assert p["body"].grad[0].abs().sum() > 0 and p["body"].grad[1, 6:].abs().sum() == 0  # no gradient from padding
    away = sum(w * dtw_cost(pairwise_part_cost(p[k][b, : n[b]].detach(), r[k][1 - b, : n[1 - b]], None, "root"))[0] for b in range(2) for k, w in (("body", 1.0), ("lhand", 0.5), ("rhand", 0.5)))
    got = protocol_loss(p, r, mask, torch.tensor([1, 0]), 0.2)
    assert abs(float(got) * sum(n) * 0.10 - (want - 0.2 * away)) < 1e-3 * want


def test_the_other_clip_never_says_the_same_sentence():
    from methods.articulator_flow.losses import another

    texts = ["a", "a", "b", "c", "b"]
    for seed in range(20):
        assert all(texts[k] != texts[i] for i, k in enumerate(another(texts, np.random.default_rng(seed))))
    assert another(["a", "a"], np.random.default_rng(0)) == [0, 1]


def test_a_network_can_write_the_prototypes_from_the_names_alone():
    torch.manual_seed(0)
    net = SignAnchorFlow(6, qwen_config=TINY, phases=6, latent_dim=8, writes=True)
    assert net.proto is None and not any(k.startswith("proto") for k in net.state_dict())  # no table to look up
    sign, pieces = torch.tensor([[1, 3, 4, 2], [1, 4, 3, 2]]), torch.tensor([[[-1, -1], [5, 9], [7, -1], [-1, -1]], [[-1, -1], [7, -1], [5, 9], [-1, -1]]])
    form = net.prototypes(sign, pieces)
    assert form.shape == (2, 4, 6, 8) and not form.any()  # it starts at the mean motion
    # least squares on uses of the two names finds their means, wherever the names stand
    want = torch.randn(6, 6, 8)
    opt = torch.optim.Adam([*net.form.parameters(), *net.signs.parameters()], lr=3e-3)
    for _ in range(400):
        uses = want[sign] + 0.3 * torch.randn(2, 4, 6, 8)
        loss = (net.prototypes(sign, pieces) - uses).square().mean()
        opt.zero_grad(), loss.backward(), opt.step()
    form = net.prototypes(sign, pieces).detach()
    assert (form - want[sign]).square().mean() < 0.02
    assert torch.allclose(form[0, 1], form[1, 2]) and torch.allclose(form[0, 2], form[1, 1])
    assert SignAnchorFlow(6, qwen_config=TINY).prototypes(sign, pieces) is None  # V23 starts from noise


def test_the_table_of_means_is_looked_up_by_name():
    net = SignAnchorFlow(6, qwen_config=TINY, phases=6, latent_dim=8)
    net.proto.copy_(torch.randn(6, 6, 8))
    sign = torch.tensor([[1, 5, 2]])
    assert torch.equal(net.prototypes(sign, torch.zeros(1, 3, 2, dtype=torch.long)), net.proto[sign]) and net.form is None


def test_written_prototypes_depend_on_the_evidence_of_their_own_sign_only():
    torch.manual_seed(0)
    net = SignAnchorFlow(6, qwen_config=TINY, phases=6, latent_dim=8, writes=True, surety=True)
    torch.nn.init.normal_(net.form[-1].weight, std=0.1)
    sign, pieces, nan = torch.tensor([[1, 3, 4, 2]]), torch.tensor([[[-1, -1], [5, 9], [7, -1], [-1, -1]]]), float("nan")
    form = lambda *z: net.prototypes(sign, pieces, torch.tensor([z]))
    assert torch.allclose(form(nan, 3.0, 0.0, nan), net.prototypes(sign, pieces))  # it starts without an effect
    torch.nn.init.normal_(net.form_sure[-1].weight, std=0.1)
    d = (form(nan, 3.0, 0.0, nan) - form(nan, -1.0, 0.0, nan)).abs().amax((-1, -2))[0]
    assert d[1] > 1e-3 and (d[[0, 2, 3]] == 0).all()
    assert not torch.allclose(form(nan, nan, 0.0, nan), form(nan, 0.0, 0.0, nan))  # not known is not a z of 0
    table = SignAnchorFlow(6, qwen_config=TINY, phases=6, latent_dim=8, surety=True)
    assert table.form is None and table.form_sure is None  # the table of means does not change with it


def test_a_form_in_context_depends_on_its_neighbours_and_its_own_time_only():
    torch.manual_seed(0)
    net = SignAnchorFlow(9, qwen_config=TINY, phases=6, latent_dim=8, writes=True, surety=True, beside=1).eval()
    for q in (net.form[-1], net.signs, net.form_sure[-1]):  # as after some training
        torch.nn.init.normal_(q.weight, std=0.1)
    sign, pieces = torch.tensor([[1, 5, 6, 7, 8, 2]]), torch.randint(0, 128, (1, 6, 2))
    start, end, item = torch.tensor([[0.0, 2, 5, 6, 9, 12]]), torch.tensor([[2.0, 5, 6, 9, 12, 14]]), torch.ones(1, 6, dtype=torch.bool)
    z = torch.tensor([[float("nan"), 1.0, 2.0, 0.5, 3.0, float("nan")]])
    form = lambda sign=sign, start=start, end=end, item=item, z=z, n=6: net.prototypes(sign[:, :n], pieces[:, :n], z[:, :n], None, start[:, :n], end[:, :n], item[:, :n])[0]
    moved = lambda a, b: [k for k in range(len(a)) if not torch.allclose(a[k], b[k], atol=1e-6)]
    x = form()
    assert x.shape == (6, 6, 8)
    assert moved(x, form(sign=torch.tensor([[1, 5, 6, 3, 8, 2]]))) == [2, 3, 4]
    assert moved(x, form(z=torch.tensor([[float("nan"), 1.0, 2.0, 0.5, 0.0, float("nan")]]))) == [3, 4, 5]
    later, longer = start.clone(), end.clone()
    later[0, 3], longer[0, 2] = 7.0, 7.0  # the third sign lasts longer, the fourth begins later
    assert moved(x, form(start=later, end=longer)) == [1, 2, 3, 4]
    # a shorter plan of a batch: what stands behind its end does not matter
    short, other = torch.tensor([[1, 1, 1, 1, 0, 0]]).bool(), torch.tensor([[1, 5, 6, 7, 3, 4]])
    a, b = form(item=short), form(sign=other, item=short)
    assert moved(a[:4], b[:4]) == [] and moved(a[:4], form(n=4)) == []
    net.form.train(), setattr(net, "training", True)  # while learning a neighbour is false now and then, never the sign itself
    net.form[1].p = 0.0  # its dropout
    seen = torch.stack([form() for _ in range(400)])
    same = (seen - x).abs().amax((-1, -2)) < 1e-5
    assert 0.5 < same[:, 2].float().mean() < 0.8  # 0.8 for each of the two neighbours


def test_a_network_of_all_corpora_tells_the_same_name_apart_by_corpus():
    torch.manual_seed(0)
    net = SignAnchorFlow(6, qwen_config=TINY, phases=6, latent_dim=8, writes=True, tongues=3)
    torch.nn.init.normal_(net.form[-1].weight, std=0.1)
    sign, pieces, lang = torch.tensor([[1, 3, 2]] * 2), torch.tensor([[[-1, -1], [5, 9], [-1, -1]]] * 2), torch.tensor([0, 2])
    x = net.prototypes(sign, pieces, lang=lang)
    assert torch.equal(x[0], x[1]) and torch.allclose(x, net.prototypes(sign, pieces))  # it starts without an effect
    torch.nn.init.normal_(net.tongue.weight, std=0.1)
    x = net.prototypes(sign, pieces, lang=lang)
    assert (x[0] - x[1]).abs().max() > 1e-3
    assert SignAnchorFlow(6, qwen_config=TINY).tongue is None  # a network of one corpus has no such weights


def test_dropout_inside_the_language_model_is_for_training_only():
    torch.manual_seed(0)
    net = SignAnchorFlow(9, qwen_config=TINY).eval()
    text, mask, lang, tok = batch()
    y, t = torch.randn(2, 12, 128), torch.zeros(2, 12)
    before = net.flow(text, mask, lang, y, t, tok)
    loosen(net.qwen, 0.3)
    assert torch.equal(net.flow(text, mask, lang, y, t, tok), before)
    net.qwen.train()  # what is left of the network has dropouts of its own, still switched off
    one, two = (net.flow(text, mask, lang, y, t, tok) for _ in range(2))
    assert not torch.allclose(one, two, atol=1e-3) and one[0].isfinite().all()


def test_a_state_without_3d_feedback_can_be_the_start():
    torch.manual_seed(0)
    old = CheremeAnchorFlowLLM(None, qwen_config_override=TINY, use_proprio_feedback=False, use_lexical_phase=False).eval()
    new = SignAnchorFlow(9, qwen_config=TINY).eval()
    new.load_v23(old.state_dict())
    text, mask, lang, tok = batch()
    noise, seen = torch.randn(2, 12, 128), lambda x, m: torch.randn(2, 12, 124)
    y = old.sample(text, mask, lang, tok, steps=6, cfg_scale=1.0, noise=noise)
    assert torch.allclose(new.rollout(text, mask, lang, tok, noise, feel=seen), y, atol=2e-4)  # what it feels has no effect yet
    broken = {k: v for k, v in old.state_dict().items() if not k.startswith("out_head.")}
    with pytest.raises(ValueError):
        SignAnchorFlow(9, qwen_config=TINY).load_v23(broken)


def test_the_best_answer_of_the_length_loss_is_the_mean_length():
    from methods.articulator_flow.losses import count_loss

    real = torch.tensor([20.0, 30.0, 70.0])
    guess = torch.linspace(25, 60, 351)
    loss = torch.stack([count_loss(u.expand(3), real) for u in guess])
    assert abs(guess[loss.argmin()].item() - 40.0) < 0.06
    assert count_loss(real, real).abs() < 1e-6 and loss.min() > 0


def test_a_sentence_loses_words_but_never_all_of_them():
    from methods.articulator_flow.losses import count_loss
    from methods.articulator_flow.train import hide_words

    torch.manual_seed(0)
    mask = torch.arange(12)[None] < torch.randint(1, 13, (4000, 1))
    keep, whole = hide_words(mask, 0.5)
    assert not (keep & ~mask).any() and keep.any(1).all()
    assert torch.equal(whole, (keep == mask).all(1)) and 0.5 < whole.float().mean() < 0.7
    long = mask.sum(1) == 12
    part = keep[long & ~whole].sum(1).float() / 12
    assert part.min() < 0.1 and part.max() > 0.9 and 0.4 < part.mean() < 0.6  # any part, from one word to nearly all
    assert hide_words(mask, 0.0)[1].all()
    # the length of a clip is learned from whole sentences only
    u, n = torch.tensor([5.0, 9.0, 7.0]), torch.tensor([6, 6, 6])
    assert torch.allclose(count_loss(u, n, torch.tensor([True, False, True])), count_loss(u[[0, 2]], n[[0, 2]]))
    assert count_loss(u, n, torch.zeros(3, dtype=torch.bool)) == 0


def test_the_draft_starts_at_the_forms_and_only_the_trunk_stays_calm():
    from methods.articulator_flow.cascade import CascadeFlow

    torch.manual_seed(0)
    net = CascadeFlow(6, qwen_config=TINY, latent_dim=128, width=48, depth=2, phases=6, surety=True, writes=True).eval()
    for q in net.out_head[-1].parameters():
        q.data.zero_()
    text, mask, lang, tok = batch()
    base, noise, seen = torch.randn(2, 12, 128), torch.randn(2, 12, 128), lambda x, m: x[..., :124] * 0.1
    anchor, calm = torch.randn(2, 12, 64), torch.randn(2, 12, 64)
    w = tok.float()[..., None]
    assert torch.allclose(net.rollout(text, mask, lang, tok, noise, anchor, seen, base=base), base * w, atol=1e-6)  # untrained = the forms as they are
    for q in (*net.out_head[-1].parameters(), *(p for f in net.articulators.leave for p in f.parameters())):
        q.data.normal_(0, 0.05)
    one, two = (net.rollout(text, mask, lang, tok, noise, q, seen, base=base) for q in (anchor, calm))
    mix = net.rollout(text, mask, lang, tok, noise, anchor, seen, base=base, calm=calm, trunk=32)
    draft = net.rollout(text, mask, lang, tok, noise, anchor, seen, base=base, calm=calm, trunk=32, both=True)[1]
    first, second = (net.draft(text, mask, lang, tok, q, base=base)[1] * w for q in (anchor, calm))
    assert torch.allclose(draft, torch.cat([second[..., :32], first[..., 32:]], -1), atol=1e-5) and not torch.allclose(one, two, atol=1e-3)
    assert torch.allclose(net.rollout(text, mask, lang, tok, noise, anchor, seen, base=base, calm=anchor), one, atol=1e-5) and not torch.allclose(mix, one, atol=1e-4)


def test_clips_are_left_out_with_all_clips_of_their_sentence():
    from methods.articulator_flow.train import hold_out

    texts = [f"sentence {i % 40}" for i in range(200)]  # five clips of every sentence
    out = hold_out(texts, 12, np.random.default_rng(0))
    gone = {texts[i] for i in out}
    assert len(out) == 15 and len(gone) == 3 and len(set(out.tolist())) == 15
    assert not gone & {texts[i] for i in np.setdiff1d(np.arange(200), out)}
    assert (out == hold_out(texts, 12, np.random.default_rng(0))).all() and (out != hold_out(texts, 12, np.random.default_rng(1))).any()


def test_bent_fingers_pay_off_in_the_error_of_the_benchmark_but_not_in_the_other_losses():
    from methods.articulator_flow.geometry import canonical_hand_coords, palm_orthonormal_frame
    from methods.articulator_flow.losses import chain_loss, protocol_loss

    def state(hand, body):
        frame = palm_orthonormal_frame(hand)
        return dict(body=body, lhand=hand, rhand=hand, lhand_c=canonical_hand_coords(hand, frame), rhand_c=canonical_hand_coords(hand, frame), palm_rot=torch.stack([frame, frame], -3))

    b, s = 2, 14
    finger, joint = torch.meshgrid(torch.arange(5.0), torch.arange(1.0, 5.0), indexing="ij")
    flat = torch.stack([0.04 + 0.03 * joint, 0.02 * (finger - 2), torch.zeros_like(joint)], -1).flatten(0, 1)
    hand = torch.cat([torch.zeros(1, 3), flat])[None, None].expand(b, s, 21, 3).clone()  # an open flat hand
    body, mask = torch.randn(b, s, 12, 3) * 0.1, torch.ones(b, s, dtype=torch.bool)
    away = torch.tensor([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]) @ torch.tensor([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]])  # faces the wrong way
    near = hand.clone()
    near[:, :, 5:] = near[:, :, 5:] * torch.tensor([0.75, 1.0, 1.0]) + torch.tensor([0.01, 0, 0])  # fingers bent, a shorter reach
    units, ref = dict(arms=0.1, palms=1.0, fingers=0.03), state(hand, body)
    open_, bent = state(hand @ away, body), state(near @ away, body)
    assert protocol_loss(bent, ref, mask) < protocol_loss(open_, ref, mask)
    assert protocol_loss(bent, ref, mask, shape=True) > protocol_loss(open_, ref, mask, shape=True) and protocol_loss(ref, ref, mask, shape=True).abs() < 1e-3
    assert chain_loss(bent, ref, mask, units) > chain_loss(open_, ref, mask, units) + 0.05
    assert chain_loss(ref, ref, mask, units).abs() < 1e-3
    mixed = {k: v.flip(0) for k, v in state(hand, body).items()}
    other = torch.tensor([1, 0])
    assert chain_loss(mixed, ref, mask, units, other, 0.5) > chain_loss(ref, ref, mask, units, other, 0.5)  # the clip of the other sentence is worse than the own one


def test_two_sentences_are_apart_by_one_unit():
    from methods.articulator_flow.losses import chance

    rng = np.random.default_rng(0)
    body = lambda k: dict(body=torch.full((1, 6, 12, 3), float(k)), palm_rot=torch.full((1, 6, 2, 3, 3), float(k)), lhand_c=torch.full((1, 6, 21, 3), float(k)), rhand_c=torch.full((1, 6, 21, 3), float(k)))
    clips = [torch.full((6, 211), float(k)) for k in (0, 0, 1, 1)]
    got = chance(clips, ["a", "a", "b", "b"], lambda x: body(x[0, 0, 0]), rng, 20)  # never two clips of one sentence
    assert np.allclose([got["arms"], got["palms"], got["fingers"]], [3**0.5, 3.0, 3**0.5], atol=1e-4)


def test_the_size_term_sees_small_movements_not_places_and_not_a_hand_at_rest():
    from methods.articulator_flow.losses import size_loss

    torch.manual_seed(0)
    b, s, units = 2, 30, dict(arms=0.06, palms=1.4, fingers=0.02)
    mask = torch.ones(b, s, dtype=torch.bool)
    mask[1, 20:] = False
    t = torch.linspace(0, 6, s)[None, :, None, None]
    wave = lambda size, *shape: size * torch.sin(t + torch.rand(b, 1, *shape) * 6)
    ref = dict(body=wave(0.1, 12, 3), palm_rot=0.6 * torch.sin(t[..., None] + torch.rand(b, 1, 2, 3, 3) * 6), lhand_c=wave(0.02, 21, 3), rhand_c=wave(0.02, 21, 3))
    scaled = lambda f, shift=0.0, keys=tuple(ref): {k: (v * f + shift if k in keys else v) for k, v in ref.items()}
    assert size_loss(ref, ref, mask, units) == 0
    assert size_loss(scaled(1.0, 0.3), ref, mask, units) < 1e-6  # another place, the same movement
    half, more = size_loss(scaled(0.5), ref, mask, units), size_loss(scaled(0.7), ref, mask, units)
    assert np.log(2) ** 2 * 0.9 < half <= np.log(2) ** 2 + 1e-6 and more < half
    assert torch.allclose(size_loss(scaled(0.5, keys=("rhand_c",)), ref, mask, units), half / 6, atol=0.02)  # one of six moving parts
    padded = {k: torch.where(mask.view(b, s, *[1] * (v.dim() - 2)), v, 9.0) for k, v in ref.items()}
    assert size_loss(padded, ref, mask, units) == 0
    rest = {k: v * 1e-3 for k, v in ref.items()}  # both nearly still: a tenth of a millimetre more or less says nothing
    assert size_loss({k: v * 2 for k, v in rest.items()}, rest, mask, units) < 1e-3


def test_time_scales_tell_a_flat_way_with_large_ends_from_signing():
    from methods.articulator_flow.losses import size_loss

    b, s, units, lags = 2, 48, dict(arms=0.06, palms=1.4, fingers=0.02), (2, 4, 8, 16)
    mask = torch.ones(b, s, dtype=torch.bool)
    mask[1, 40:] = False
    t = torch.arange(s).float()[None, :, None, None]
    raised = torch.where((t > 4) & (t < 36), 1.0, 0.0)
    way = lambda up, fast: dict(body=up * 0.12 * raised + fast * 0.05 * torch.sin(t) * torch.ones(b, 1, 12, 3),  # noqa: E731
                                palm_rot=(up * raised + fast * 0.4 * torch.sin(t))[..., None] * torch.ones(b, 1, 2, 3, 3),
                                lhand_c=(up * 0.03 * raised + fast * 0.012 * torch.sin(t)) * torch.ones(b, 1, 21, 3), rhand_c=(up * 0.03 * raised + fast * 0.012 * torch.sin(t)) * torch.ones(b, 1, 21, 3))
    real, flat = way(1.0, 1.0), way(1.2, 0.0)  # the same spread over the clip, but nothing moves while the arms are up
    whole, scales = size_loss(flat, real, mask, units), size_loss(flat, real, mask, units, lags=lags)
    assert whole < 0.01 and scales > 5 * whole and scales > 0.05
    assert size_loss(real, real, mask, units, lags=lags) == 0
    padded = {k: torch.where(mask.view(b, s, *[1] * (v.dim() - 2)), v, 9.0) for k, v in real.items()}
    assert size_loss(padded, real, mask, units, lags=lags) == 0
    later = {k: v.roll(1, 1) for k, v in way(0.0, 1.0).items()}  # the same movement a little later costs nearly nothing
    assert size_loss(later, way(0.0, 1.0), torch.ones_like(mask), units, lags=lags) < 1e-3
    short = {k: v[:, :3] for k, v in real.items()}  # a clip shorter than a time scale is judged by the others
    assert size_loss(short, short, mask[:, :3], units, lags=lags) == 0


def _moving(clips: int, states: int, size: float, seed: int) -> tuple[dict, torch.Tensor]:
    """smooth random 3D states with movements of a given size, and their mask; the last clip is shorter"""
    g = torch.Generator().manual_seed(seed)

    def wave(*shape):
        return F.avg_pool1d(torch.randn(clips, int(np.prod(shape)), states + 6, generator=g), 7, 1).transpose(1, 2).unflatten(2, shape) * size

    turn = torch.linalg.qr(torch.eye(3) + 0.5 * wave(2, 3, 3))[0]
    mask = torch.ones(clips, states, dtype=torch.bool)
    mask[-1, states * 3 // 4 :] = False
    return dict(body=0.2 * wave(12, 3), palm_rot=turn, lhand_c=0.05 * wave(21, 3), rhand_c=0.05 * wave(21, 3)), mask


def test_the_critic_sees_movement_but_not_where_somebody_sits_nor_padding():
    from methods.articulator_flow.critic import Critic

    st, m = _moving(3, 40, 1.0, 0)
    c = Critic.of([(st, m)], width=16)
    seen = c.scores(c.look(st, m), m)
    assert seen.shape == (4, 3, 40)
    away = {**st, "body": st["body"] + torch.tensor([0.3, -0.1, 0.2])}
    assert torch.allclose(c.scores(c.look(away, m), m)[:, m], seen[:, m], atol=1e-4)
    junk = {k: torch.where(m.view(*m.shape, *[1] * (v.ndim - 2)), v, v + 5) for k, v in st.items()}
    assert torch.allclose(c.scores(c.look(junk, m), m)[:, m], seen[:, m], atol=1e-4)
    slow = {**st, "body": st["body"] * 0.5}
    assert not torch.allclose(c.scores(c.look(slow, m), m)[0][m], seen[0][m], atol=1e-2)


def test_what_the_critic_holds_against_small_movements_makes_them_larger():
    from methods.articulator_flow.critic import Critic

    torch.manual_seed(0)
    c = Critic.of([_moving(8, 40, 1.0, 0)], width=24, lr=2e-3)
    small, m = _moving(8, 40, 0.4, 1)
    small = {k: v.clone().requires_grad_() for k, v in small.items() if k != "palm_rot"} | {"palm_rot": small["palm_rot"]}
    before = {k: float(small[k].detach().std()) for k in ("body", "lhand_c", "rhand_c")}
    opt = torch.optim.Adam([dict(params=[small["body"]], lr=4e-3), dict(params=[small["lhand_c"], small["rhand_c"]], lr=1e-3)])
    for k in range(120):
        real, _ = _moving(8, 40, 1.0, 100 + k)
        c.learn(small, real, m)
        if k == 30:
            assert min(c.caught(small, real, m)[i] for i in (0, 3)) > 60
        if k >= 30:
            opt.zero_grad()
            c.objection(small, real, m).backward()
            opt.step()
    assert all(q.grad is None or not q.grad.isnan().any() for q in c.judges.parameters())
    after = {k: float(small[k].detach()[:, :, 3:7].std() if k == "body" else small[k].detach().std()) for k in before}
    assert all(after[k] > 1.2 * before[k] for k in before), (before, after)


def test_the_objection_pushes_by_its_share_of_the_error():
    from methods.articulator_flow.critic import with_objection

    z = torch.randn(2, 5, 3, requires_grad=True)
    y = z * 1.0
    error, other = (3 * y).square().mean(), (y - 7).abs().mean()
    a = torch.autograd.grad(error, y, retain_graph=True)[0]
    b = torch.autograd.grad(other, y, retain_graph=True)[0]
    value, w = with_objection(error, other, y, 0.5)
    assert float(value.detach()) == pytest.approx(float(error.detach()))
    value.backward()
    assert torch.allclose(z.grad, a + w * b) and float((w * b).norm() / a.norm()) == pytest.approx(0.5, rel=1e-4)


def test_how_clear_a_sign_is_asked_to_be():
    from methods.articulator_flow.infer import clearness

    usual = torch.tensor([[0.4, 3.5], [2.0, -1.0]])
    assert torch.equal(clearness(2, usual), torch.full((2, 2), 2.0)) and torch.equal(clearness("usual", usual), usual)
    assert torch.allclose(clearness("usual+1.5", usual), usual + 1.5)
    assert torch.equal(clearness("least2", usual), torch.tensor([[2.0, 3.5], [2.0, 2.0]]))
    assert torch.equal(clearness("signed", usual, usual + 1), usual + 1)
    with pytest.raises(ValueError):
        clearness("signed", usual, torch.zeros(2, 2))


def test_a_planned_sign_is_as_clear_as_where_it_is_signed():
    from methods.articulator_flow.plans import END, RARE, SignBook, evidence_of_names

    book = SignBook(["a", "b", "c"], None)
    plans = [[("a", 0, 1), ("b", 1, 2)], [("a", 0, 1)], None, [("a", 0, 1), ("x", 1, 2)]]
    usual, signed = evidence_of_names(book, plans, [[4.0, 0.0], [-1.0], None, [6.0, 2.5]], over=2.0, lean=5.0)
    every = (4 + 6 + 2.5) / 3
    at = [RARE, *(book.index[k] for k in "abc")]
    assert len(usual) == len(signed) == len(book) == END + 4 and torch.allclose(usual[at], torch.tensor([2.5, 3.0, 0.0, 0.0]))
    assert torch.allclose(signed[at], torch.tensor([(2.5 + 5 * every) / 6, (10 + 5 * every) / 7, every, every]))


def test_the_network_that_only_estimates_shows_the_draft_of_the_cascade():
    from methods.articulator_flow.cascade import CascadeFlow, DraftFlow

    torch.manual_seed(0)
    kw = dict(qwen_config=TINY, latent_dim=128, width=48, depth=2, phases=6)
    whole = CascadeFlow(6, **kw).eval()
    kw.pop("width"), kw.pop("depth")
    alone = DraftFlow(6, **kw).eval()
    alone.load_state_dict({k: v for k, v in whole.state_dict().items() if not k.startswith("articulators.")})
    text, mask, lang, tok = batch()
    base, noise = torch.randn(2, 12, 128), torch.randn(2, 12, 128)
    for net in (whole, alone):
        torch.manual_seed(1)
        for q in net.out_head[-1].parameters():
            q.data.normal_(0, 0.05)
    y = alone.rollout(text, mask, lang, tok, noise, base=base)
    assert torch.allclose(y, whole.draft(text, mask, lang, tok, base=base)[1] * tok[..., None], atol=1e-5)
    assert torch.equal(y, alone.rollout(text, mask, lang, tok, noise * 3, base=base)) and not torch.allclose(y, base * tok[..., None], atol=1e-3)


def test_the_transport_sees_its_own_state_over_a_short_window_and_nothing_else():
    from methods.articulator_flow.transport import Carrier, carry, carry_loss

    torch.manual_seed(0)
    make = lambda **kw: Carrier(16, width=24, depth=2, heads=2, window=2, **kw).eval()
    net, told = make(), make(told=True)
    tok = torch.arange(20)[None] < torch.tensor([20, 13])[:, None]
    y, start, t = torch.randn(2, 20, 16), torch.randn(2, 20, 16), torch.rand(2)
    assert not net(y, t, tok, start).any()  # untrained: the estimate stays
    assert torch.allclose(carry(net, start, tok, torch.zeros_like(y)), start * tok[..., None])
    for m in (net, told):
        for q in m.parameters():
            q.data.normal_(0, 0.1) if q.dim() > 1 else None
    v = net(y, t, tok, start)
    assert v.any() and torch.equal(v, net(y, t, tok, start + 1)) and not torch.allclose(told(y, t, tok, start), told(y, t, tok, start + 1), atol=1e-3)
    far = y.clone()
    far[:, 9:] += 1  # two blocks of two tokens reach four tokens
    w = net(far, t, tok, start)
    assert torch.allclose(w[:, :5], v[:, :5], atol=1e-5) and not torch.allclose(w[:, 5:9], v[:, 5:9], atol=1e-3)
    assert not v[1, 13:].any() and torch.allclose(net(y[1:, :13], t[1:], tok[1:, :13], start)[0], v[1, :13], atol=1e-5)
    net.train()
    carry_loss(net, start, y, tok, 0.3).backward()
    assert all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters())


def test_the_transport_keeps_apart_what_is_far_apart():
    """two kinds of estimates, each the mean of its clips: blind, the flow gives each kind its spread back and mixes none of them"""
    from methods.articulator_flow.transport import carry, learn

    rng = torch.Generator().manual_seed(0)
    kind = (torch.arange(64) % 2 * 2.0 - 1).view(-1, 1, 1) * 2
    real = kind + 0.5 * torch.randn(64, 6, 16, generator=rng)
    net = learn([(k.expand(6, 16), y) for k, y in zip(kind, real)], 250, batch=32, lr=3e-3, spread=0.1, device="cpu", log=lambda q: None, width=32, depth=1, heads=2, window=2, dropout=0.0)
    tok = torch.ones(64, 6, dtype=torch.bool)
    y = carry(net, kind.expand(-1, 6, 16), tok, 0.1 * torch.randn(64, 6, 16, generator=rng), 8)
    assert ((y.mean((1, 2)) > 0) == (kind[:, 0, 0] > 0)).all() and 0.25 < float((y - kind).std()) < 0.8


def test_slow_movement_stays_as_estimated():
    from methods.articulator_flow.transport import bands, slower

    mask = torch.arange(200)[None] < torch.tensor([200, 120])[:, None]
    t = torch.arange(200) / 25
    wave = lambda hz: torch.sin(2 * torch.pi * hz * t)[None, :, None].expand(2, -1, 133) * mask[..., None]
    low = slower(wave(1.0), mask, 1.0)
    assert abs(float(low[0, 60:140].abs().max()) - 0.5) < 0.02 and not low[1, 120:].any()  # half of the amplitude at the border
    assert torch.allclose(slower(torch.ones(2, 200, 133), mask, 1.0), mask[..., None].float().expand(-1, -1, 133), atol=1e-5)  # a posture is slow
    estimate, carried = wave(0.2), wave(0.2) + (0.7 + 0.1 * wave(8.0)) * mask[..., None]
    out = bands(estimate, carried, mask, (1.0, 0.0, 0.0))
    assert torch.allclose(out[..., :30], (estimate + 0.1 * wave(8.0))[..., :30], atol=1e-2) and torch.equal(out[..., 30:], carried[..., 30:])
    assert not out[1, 120:].any() and torch.equal(bands(estimate, carried, mask, (0, 0, 0)), carried)


def test_what_is_held_stays_on_the_way():
    from methods.articulator_flow.transport import Carrier, carry, slower

    torch.manual_seed(0)
    net = Carrier(16, width=24, depth=1, heads=2, window=2).eval()
    for q in net.parameters():
        q.data.normal_(0, 0.1) if q.dim() > 1 else None
    tok = torch.arange(40)[None] < torch.tensor([40, 25])[:, None]
    start, noise = torch.randn(2, 40, 16), 0.1 * torch.randn(2, 40, 16)
    free, held = carry(net, start, tok, noise, 8), carry(net, start, tok, noise, 8, hold=1.0)
    off = [slower((y - start)[..., :8], tok, 0.3, 25 / 4).abs().mean() for y in (free, held)]
    assert float(off[1]) < 0.2 * float(off[0]) and not torch.allclose(free[..., 8:], held[..., 8:], atol=1e-4)
    assert not held[1, 25:].any()


def test_the_clip_length_does_not_decide_which_motion_is_best():
    from methods.articulator_flow.train import judged

    early, late = dict(units=0.257, length=0.0, dtw=1.1955, error=1.0317), dict(units=0.2768, length=0.0, dtw=1.1891, error=1.0231)
    assert judged(late, True) < judged(early, True)
    assert judged(dict(dtw=1.0, size=0.1, caught=0.4, error=0.9), True) == 1.1
    early, late = dict(units=0.1294, length=0.0343, form=0.9517, draft=0.9333), dict(units=0.1402, length=0.0362, form=0.9488, draft=0.9315)  # PHOENIX, first phase
    assert judged(late, False) < judged(early, False)


def test_a_phase_goes_back_to_its_best_weights_and_ends_by_itself():
    from methods.articulator_flow.train import Cuts

    plan = Cuts(patience=20, cuts=2)
    assert plan.rate(0) == pytest.approx(1 / 150) and plan.rate(149) == plan.rate(5000) == 1
    assert [plan.look(s, x) for s, x in ((10, 1.0), (20, 0.9), (30, 0.95), (40, 0.93))] == ["better", "better", "on", "back"]  # a pass = 20 steps
    assert plan.rate(40) == pytest.approx(1 / 150) and plan.rate(40 + 49) == pytest.approx(1 / 3)  # short warm-up after a cut
    assert [plan.look(s, x) for s, x in ((50, 0.92), (60, 0.89), (70, 0.891), (80, 0.9))] == ["on", "better", "on", "back"]
    assert plan.rate(80 + 49) == pytest.approx(1 / 9)
    assert [plan.look(s, x) for s, x in ((90, 0.9), (100, 0.9))] == ["on", "end"] and (plan.best, plan.at) == (0.89, 60)


def test_a_second_transport_learns_the_ways_that_the_first_one_takes():
    from methods.articulator_flow.transport import Carrier, carry, own_ends

    torch.manual_seed(0)
    net = Carrier(16, width=32, depth=1, heads=2, window=2).eval()
    for q in net.parameters():
        torch.nn.init.normal_(q, std=0.1) if q.dim() > 1 else None
    starts = [torch.randn(n, 16) for n in (7, 3, 5)]
    ends = own_ends(net, starts, 0.3, batch=2)
    assert [(len(a), len(b)) for a, b in ends] == [(7, 7), (3, 3), (5, 5)]  # in the order of the clips
    for (a, b), x in zip(ends, starts, strict=True):
        assert 0 < (a - x).abs().max() < 2 and not torch.allclose(a, b)  # noised estimate, end
        tok = torch.ones(1, len(a), dtype=torch.bool)
        assert torch.allclose(carry(net, a[None], tok, torch.zeros(1, *a.shape))[0], b, atol=1e-4)  # the way of the clip alone
