"""Unit tests of methods/decide_average_transport: time line, losses, told values, decisions, transport, checkpoints."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from methods.decide_average_transport import method as M
from methods.decide_average_transport.clips import END, START, Clips, buckets, signers
from methods.decide_average_transport.hands import HandShapes, prices, settled
from methods.decide_average_transport.layers import slower
from methods.decide_average_transport.length import ClipLength
from methods.decide_average_transport.losses import JOINT, render_losses
from methods.decide_average_transport.renderer import ARM, LEFT, POSE, RIGHT, Renderer, export, layout, restore, settle
from methods.decide_average_transport.transport import PARTS, Transport, carry, levels, meeting, spread, to_time_line
from methods.decide_average_transport.warping import warping_path
from slp.data import Split
from slp.evaluation.metrics import dtw_path


def fake_joints(x):
    """linear stand-in for the kinematics: 12 body joints, 2 x 21 hand joints; arm joints and hands move with their arm"""
    lead, gen = x.shape[:-1], torch.Generator().manual_seed(0)
    trunk = x[..., [0, 1, 2, 9, 10, 11]] @ torch.randn(6, 36, generator=gen).to(x)
    body = trunk.view(*lead, 12, 3).clone()
    a, b, c = (torch.randn(*k, generator=gen).to(x) for k in ((12, 9), (45, 63), (12, 63)))
    for s in (0, 1):
        body[..., JOINT[s], :] = (x[..., ARM[s]] @ a).view(*lead, 3, 3)
    hands = [x[..., u] @ b + x[..., ARM[s]] @ c for s, u in enumerate((LEFT, RIGHT))]
    return 0.05 * body, 0.05 * torch.stack(hands, -2).view(*lead, 2, 21, 3)


def clips(clear=None, least=1):
    rng, n = np.random.default_rng(0), [44, 60, 52, 48]
    c = Clips([rng.normal(size=(k, POSE)).astype(np.float32) for k in n], ["a", "b", "c", "d"], ["Ann", "Bob", "Ann", "Ann"], fake_joints, lambda x: x, "cpu")
    c.set_items([[("A", 5, 20), ("B" if k != 60 else "C", 20, k - 6)] for k in n], clear, least)
    return c


def test_warping_path_matches_the_evaluator():
    rng = np.random.default_rng(0)
    for k in range(40):
        n, m = rng.integers(2, 40, 2)
        c = rng.random((n, m)) if k % 2 else rng.integers(0, 3, (n, m)).astype(float)  # ties too
        for a, b in zip(warping_path(c), dtw_path(c)):
            assert np.array_equal(a, b)


def test_layout_covers_the_clip_in_order():
    ld, item = torch.tensor([[0.0, 1.0, 0.5, 0.0], [0.2, 0.1, 0.0, 0.0]]), torch.tensor([[True] * 4, [True, True, True, False]])
    a, e, own, mask = layout(ld, item, torch.tensor([40, 21]), 40)
    assert mask.sum(1).tolist() == [40, 21] and a[0, 0] == 0 and e[0, 3] == 40 and e[1, 2] == 21
    for b, n in enumerate((40, 21)):
        o = own[b, :n]
        assert (o[1:] >= o[:-1]).all() and set(o.tolist()) == set(range(int(item[b].sum())))


def test_perfect_output_has_no_loss():
    torch.manual_seed(1)
    x, mask, ok, flat = torch.randn(2, 24, POSE), torch.arange(24)[None] < torch.tensor([24, 17])[:, None], torch.ones(2, 24, 2, dtype=torch.bool), torch.randn(POSE)
    ok[0, 5:12, 0], x[0, 5:12, LEFT] = False, flat[LEFT]
    body, hands = fake_joints(x)
    y = torch.cat((x, torch.where(ok, -30.0, 30.0), x[..., ARM[0]], x[..., ARM[1]]), -1)
    loss = render_losses(fake_joints, y, dict(x=x, body=body, hands=hands, ok=ok, mask=mask), flat)
    for k in ("pose", "joint", "choice", "state"):
        assert float(loss[k]) == pytest.approx(0, abs=1e-4), k


def test_a_batch_keeps_signs_and_how_clear_they_are():
    c = clips([[0.2, 0.9]] * 4, least=2)
    assert c.vocab == sorted(["A", "B", START, END])  # C is signed once: no entry of its own
    b = c.batch(np.arange(4), np.random.default_rng(0), stretch=0.0)
    assert torch.allclose(b["x"][1, :60], c.x[44:104], atol=1e-5) and b["mask"].sum(1).tolist() == [44, 60, 52, 48]
    g = b["g"][0].gather(0, b["own"][0, :44]).tolist()
    assert [c.vocab[k] for k in g] == [START] * 5 + ["A"] * 15 + ["B"] * 18 + [END] * 6
    assert b["g"][1].tolist()[2] == len(c.vocab) and torch.allclose(b["clear"], torch.tensor([1.0, 0.2, 0.9, 1.0]).expand(4, -1))
    s = c.batch(np.arange(4), np.random.default_rng(3), stretch=0.2)
    assert (s["frames"] != torch.tensor([44, 60, 52, 48])).any() and (s["e"] - s["a"])[s["item"]].min() >= 1
    assert sorted(np.concatenate([q for q, _ in zip(buckets(c, 2, np.random.default_rng(1)), range(2))]).tolist()) == [0, 1, 2, 3]


def test_signers_are_read_from_the_clip_names():
    assert signers("csl", ["S000020_P0003_T00", "x"], "") == ["3".zfill(4), "?"] and signers("how2sign", ["-abc_12-5-rgb_front"], "") == ["5"]
    c = clips()
    assert c.signers == ["Ann", "Bob"] and c.share.tolist() == [0.75, 0.25] and c.batch(np.arange(4), np.random.default_rng(0))["signer"].tolist() == [0, 1, 0, 0]


def test_what_is_told_changes_the_rendering():
    net = Renderer(5, 16, 2, 32, 2, 4, 0.0, 3)
    torch.nn.init.normal_(net.item[-1].weight), torch.nn.init.normal_(net.post[-1].weight)
    for b in net.blocks:
        torch.nn.init.normal_(b.b.ad.weight, std=0.1)
    g, item, n = torch.tensor([[0, 1, 2]]), torch.ones(1, 3, dtype=torch.bool), torch.tensor([24])
    memory, meaning = net.read(torch.randn(1, 5, 16), torch.ones(1, 5, dtype=torch.bool), n, torch.rand(1, 1, 5))

    def out(clear, who, guess=0.0):
        s = torch.tensor([who])
        h, ld = net.encode(g, torch.full((1, 3), clear), torch.full((1, 3), guess), item, s, meaning)
        return net.split(net(h, *layout(0 * ld, item, n, 24), s, memory))

    y, shape = out(0.5, 0)
    assert y.shape == (1, 24, POSE + 26) and shape.shape == (1, 24, 2, 3) and net.hidden == 2
    assert not torch.allclose(y, out(0.9, 0)[0]) and not torch.allclose(y, out(0.5, 1)[0]) and not torch.allclose(y, out(0.5, 0, 1.0)[0])


def test_the_mean_over_signers_keeps_the_amplitude_of_one():
    t, mask = torch.arange(40.0)[None, :, None], torch.arange(40)[None] < 36
    a, b = torch.sin(t / 3).expand(1, 40, POSE + 26), torch.cos(t / 3).expand(1, 40, POSE + 26) + 1.0
    y, m = restore([a, b], [0.5, 0.5], mask), 0.5 * a + 0.5 * b
    sd = lambda x: x[0, :36, 0].std(correction=0)  # noqa: E731
    assert sd(y) == pytest.approx(float((0.5 * sd(a) ** 2 + 0.5 * sd(b) ** 2).sqrt()), rel=1e-4) and sd(m) < 0.8 * sd(y)
    assert torch.allclose(y[0, :36].mean(0), m[0, :36].mean(0), atol=1e-5) and torch.equal(y[..., POSE : POSE + 2], m[..., POSE : POSE + 2])
    assert torch.equal(restore([a], [1.0], mask), a)


def test_settle_and_export_follow_the_state():
    x, flat, mask = torch.randn(1, 24, POSE), torch.randn(POSE), torch.ones(1, 24, dtype=torch.bool)
    gone = torch.where(torch.arange(24) >= 12, 30.0, -30.0)[None, :, None].repeat(1, 1, 2)
    y = torch.cat((x, gone, torch.full((1, 24, 24), 7.0)), -1)
    z, p = settle(y, mask, flat)
    assert torch.allclose(z[0, 12:, ARM[0]], torch.tensor(7.0)) and torch.allclose(z[0, :8, ARM[0]], x[0, :8, ARM[0]])  # the arm is down by the time the hand goes
    out = export(z, p, [20], flat)[0]
    assert out.shape == (20, POSE) and np.allclose(out[12:, 30:120], flat[30:120].numpy()) and np.allclose(out[:12, 30:120], x[0, :12, 30:120].numpy())


def test_length_predictor_recovers_a_simple_rule():
    rng = np.random.default_rng(0)
    words = rng.integers(3, 30, 400)
    texts = ["wort " * int(w) + str(k) for k, w in enumerate(words)]
    x = np.concatenate((rng.normal(size=(400, 8)), np.stack((np.log(words), np.log(words), words / 20, words / 20, 0 * words), 1)), 1)
    n = 12.0 * words * np.exp(rng.normal(0, 0.05, 400))
    p = np.array(ClipLength().fit(x[:300], n[:300], texts[:300])(x[300:]))
    assert np.corrcoef(p, n[300:])[0, 1] > 0.97 and abs(p.sum() / n[300:].sum() - 1) < 0.03


def test_the_slow_part_of_trunk_and_arms_is_held():
    torch.manual_seed(0)
    net = Transport(32, 1, 4, 8, 0.0).eval()
    base, gone, mask = 0.1 * torch.randn(2, 120, POSE).cumsum(1), torch.zeros(2, 120, 2), torch.arange(120)[None] < torch.tensor([120, 100])[:, None]
    noise = 0.0 * base
    assert torch.allclose(carry(net, base, gone, mask, noise, 5), base, atol=1e-5)  # it starts as the identity
    for s in net.streams:
        torch.nn.init.normal_(s.out[-1].weight, std=0.02)
        torch.nn.init.constant_(s.out[-1].bias, 0.3)
    free, held = carry(net, base, gone, mask, noise, 5), carry(net, base, gone, mask, noise, 5, 0.7)
    slow = lambda x: slower(x - base, mask, 0.7)[..., :30][mask]  # noqa: E731
    assert slow(free).abs().mean() > 5 * slow(held).abs().mean()
    assert torch.equal(free[..., 30:] == base[..., 30:], held[..., 30:] == base[..., 30:]) and not torch.allclose(held[mask], base[mask])
    everywhere = carry(net, base, gone, mask, noise, 5, 0.7, torch.ones(2, 120, 1))
    assert torch.allclose(everywhere, free, atol=1e-5)
    down = gone.clone()
    down[:, 40:60, 0] = 1
    z = carry(net, base, down, mask, noise, 5)
    assert torch.allclose(z[:, 40:60][..., ARM[0]], base[:, 40:60][..., ARM[0]]) and not torch.allclose(z[:, 40:60][..., ARM[1]], base[:, 40:60][..., ARM[1]])


def test_a_transport_that_is_told_the_rendering_starts_from_noise():
    torch.manual_seed(0)
    net, blind = Transport(32, 1, 4, 8, 0.0, told=True).eval(), Transport(32, 1, 4, 8, 0.0).eval()
    x, base, other, gone, mask, t = *(torch.randn(3, 2, 40, POSE)), torch.zeros(2, 40, 2), torch.ones(2, 40, dtype=torch.bool), torch.full((2,), 0.5)
    for n in (net, blind):
        for q in n.streams:
            torch.nn.init.normal_(q.out[-1].weight, std=0.1)
    assert not torch.allclose(net(x, gone, mask, t, base), net(x, gone, mask, t, other)) and torch.equal(blind(x, gone, mask, t, base), blind(x, gone, mask, t, other))
    held = carry(net, base, gone, mask, x, 5, 0.7)
    slow = lambda y: slower(y - base, mask, 0.7)[..., :30].abs().mean()  # noqa: E731
    assert slow(held) < 0.2 * slow(carry(net, base, gone, mask, x, 5))  # the slow part is that of the rendering here, too


def test_every_channel_belongs_to_one_stream():
    assert sorted(PARTS[0] + PARTS[1]) == list(range(POSE))
    t = levels(200, 50, 0.25)
    assert t.shape == (200, 50) and max(len(set(r.tolist())) for r in t) == 2


def test_meeting_is_seen_by_the_distance_of_the_wrists():
    def joints(x):
        body = torch.zeros(*x.shape[:-1], 12, 3)
        body[..., 5, 0] = x[..., 0]
        return body, None

    x = torch.zeros(1, 60, POSE)
    x[0, :30, 0] = 0.5
    m = meeting(joints, x, torch.ones(1, 60, dtype=torch.bool), 0.12, 0.22)
    assert m[0, :20].abs().max() == 0 and m[0, 40:].min() == 1


def test_references_are_moved_to_the_time_line_of_the_rendering():
    c = clips()
    b = c.batch(np.arange(4), np.random.default_rng(0), stretch=0.0)
    y = to_time_line(fake_joints, b["x"], b)  # the same motion: nothing moves
    assert torch.allclose(y["x"][b["mask"]], b["x"][b["mask"]], atol=1e-3)
    s = spread(0 * b["x"][b["mask"]], b["x"][b["mask"]], b["ok"][b["mask"]], size=50)
    assert s.shape == (POSE,) and (s > 0).all()


def test_hand_shapes_are_found_and_chosen():
    gen = torch.Generator().manual_seed(0)
    real, true = torch.randn(3, 90, generator=gen), torch.arange(3).repeat_interleave(40)
    x = torch.randn(120, POSE, generator=gen)  # the arms move, the hands hold one of three shapes
    x[:, 30:120] = real[true] + 0.02 * torch.randn(120, 90, generator=gen)
    h = HandShapes(fake_joints, 3).fit(x, torch.ones(120, 2, dtype=torch.bool))
    k = h.classes(x)
    for s in (0, 1):
        assert len({(int(a), int(b)) for a, b in zip(true, k[:, s])}) == 3
    shape = (torch.arange(40) >= 20).long()[None, :, None].expand(1, 40, 2)
    f = h.fingers(shape, torch.ones(1, 40, 2, dtype=torch.bool))[0]
    assert torch.allclose(f[:16], torch.cat((h.pose[0, 0], h.pose[1, 0])).expand(16, -1)) and torch.allclose(f[24:], torch.cat((h.pose[0, 1], h.pose[1, 1])).expand(16, -1))


def test_short_visits_to_another_hand_shape_are_removed():
    k = torch.tensor([3] * 6 + [5] + [3] * 6 + [7] * 8)
    k = torch.stack((k, k.flip(0)), 1)
    seen = torch.ones_like(k, dtype=torch.bool)
    out = settled(k, seen, 7, 9)
    assert out[:, 0].tolist() == [3] * 13 + [7] * 8 and torch.equal(out[:, 1], out[:, 0].flip(0))
    assert torch.equal(settled(k, seen, 1, 9), k)
    for t in range(len(k)):  # the same as counting frame by frame, also where the hand is not seen everywhere
        seen[t, 0] = t % 4 != 1
    out = settled(k, seen, 5, 9)
    for t in range(len(k)):
        near = range(max(0, t - 2), min(len(k), t + 3))
        n = torch.bincount(k[[i for i in near if seen[i, 0]], 0], minlength=9)
        assert n[out[t, 0]] == n.max() and (out[t, 0] == k[t, 0] or n[k[t, 0]] < n.max())


def test_choices_come_up_as_often_as_they_should_and_are_right_most_often():
    gen = torch.Generator().manual_seed(0)
    share = torch.tensor([0.5, 0.3, 0.15, 0.05])
    true = torch.multinomial(share, 20000, replacement=True, generator=gen)
    p = (0.6 * torch.nn.functional.one_hot(true, 4) + share.log() + 0.3 * torch.randn(20000, 4, generator=gen)).softmax(-1)
    often = lambda k: torch.bincount(k, minlength=4) / len(k)  # noqa: E731
    first, fair = p.argmax(-1), (p - prices(p, share)).argmax(-1)
    assert often(first)[0] > 0.7 and torch.allclose(often(fair), share, atol=0.005)  # the likeliest class alone is nearly always the frequent one
    by_log = (p.log() - prices(p.log(), share)).argmax(-1)  # the same shares with another aim
    other = fair[torch.randperm(20000, generator=gen)]  # and without looking
    gain = lambda k: float(p.gather(1, k[:, None]).mean())  # noqa: E731
    assert gain(first) > gain(fair) >= gain(by_log) - 1e-4 and gain(fair) > gain(other) + 0.02


class Words:
    """stand-in for the frozen language model"""

    width, net = 16, None

    def __init__(self, *a):
        self.asks = {}

    def summary(self, texts):
        rng = np.random.default_rng(0)
        return np.concatenate((rng.normal(size=(len(texts), 8)), np.ones((len(texts), 5))), 1)

    def __call__(self, texts, plans=None):
        torch.manual_seed(0)
        t = torch.stack([torch.full((5, 16), float(ord(s[0]) % 7)) + torch.arange(5)[:, None] for s in texts])
        own = torch.zeros(len(texts), max(map(len, plans)) + 1, 5)
        own[:, 1:, 0] = 1
        return t, torch.ones(len(texts), 5, dtype=torch.bool), own


HP = dict(device="cpu", language_model="", plans=".", trained=None, together=None, again=False, debug_limit=None, told=dict(evidence=True, signer=True),
          renderer=dict(width=32, layers=1, heads=4, dropout=0.0, shapes=3, read=True, draw=False, steps=4, passes=0, batch=2, lr=1e-3, warmup=1, average=0.5, predicted_plans=0.5, least=1, hide_name=0.1, hide_signer=0.1, hide_word=0.1,
                        weights=dict(pose=1.0, joint=1.0, choice=1.0, speed=1.0, state=0.1, shape=0.2, duration=0.2)),
          transport=dict(folds=2, steady=0.24, shape_window=3, start=0.2, told=False, width=32, heads=4, window=8, layers=1, steps=3, batch=2, lr=1e-3, warmup=1, second=0.25, weights=dict(pose=1.0, joint=1.0, speed=1.0)),
          decode=dict(clear=True, signer="mean", shape=0.7, choose="law", cut="law", steps=3, hold=0.7, meet=[0.12, 0.22], guide=1.0, seed=0, batch=2))


@pytest.fixture
def run(tmp_path, monkeypatch):
    """the whole method on six clips, with stand-ins for the kinematics and the language model"""
    rng = np.random.default_rng(0)
    names, texts = [f"c{k}-{k % 2}-rgb" for k in range(6)], ["a", "b", "c", "d", "a", "b"]
    plan = {n: [["A", 0.1, 0.5], ["B", 0.5, 0.9]] for n in names}
    (tmp_path / "plans.json").write_text(json.dumps(dict(train=plan, unseen=dict(a=["B", "A"]), val=[["A"], ["Z", "B"], []])))
    (tmp_path / "evidence.json").write_text(json.dumps({n: [3.0, -1.0] if k % 2 else [2.5, 4.0] for k, n in enumerate(names)}))
    (tmp_path / "sign_planner.json").write_text(json.dumps(dict(asks={})))
    monkeypatch.setattr(M, "PROJECT_ROOT", tmp_path), monkeypatch.setattr(M, "Sentences", Words), monkeypatch.setattr(M.Method, "_joints", lambda self, x: fake_joints(x.float()))
    train = Split([dict(name=n, text=t) for n, t in zip(names, texts)], [rng.normal(size=(k, POSE)).astype(np.float32) for k in (40, 48, 44, 36, 40, 52)])
    val = Split([dict(name=f"v{k}", text=t) for k, t in enumerate(["a", "c", "x"])], [None] * 3)

    def make(**kw):
        d = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
        (d / "checkpoints").mkdir(parents=True)
        m = object.__new__(M.Method)
        cfg = dict(data=dict(source="toy", root="."), method=HP | kw)
        m.cfg, m.hparams, m.ctx = cfg, cfg["method"], SimpleNamespace(seed=0, logger=SimpleNamespace(info=lambda s: None), log_metrics=lambda *a, **k: None, run_dir=d, ckpt_dir=d / "checkpoints")
        return m

    monkeypatch.setitem(M.LANGUAGE, "toy", "xx"), monkeypatch.setitem(M.LANGUAGE, "toy2", "xx")
    monkeypatch.setattr(M.config, "compose", lambda method, data: dict(data=dict(source=data, root=".")))
    monkeypatch.setattr(M, "load_sign_smplx_split", lambda cfg, split: train)
    return make, train, val


def test_the_whole_method_runs_and_a_checkpoint_repeats_it(run):
    make, train, val = run
    m = make()
    torch.manual_seed(0)
    m.fit(train, val)
    assert m.levels["signed"][None] > m.levels["usual"][None] and set(m.levels["signed"]) == {"A", "B", None}
    assert m.law["cut"].shape == (2,) and m.law["price"].shape == (2, 3)
    out = m.predict(val.inputs)
    assert all(np.isfinite(y).all() and y.shape[1] == POSE for y in out)
    m.save()
    again = make(trained=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)))
    again.fit(train, val)
    for a, b in zip(out, again.predict(val.inputs)):
        assert np.allclose(a, b, atol=1e-5)
    more = make(trained=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)), again=True, transport=HP["transport"] | dict(start=0.4))
    more.fit(train, val)
    same = lambda a, b: all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))  # noqa: E731
    assert same(m.renderer, more.renderer) and more.vocab == m.vocab  # only the transport is learned again, with the same folds
    assert len(m.folds) == len(more.folds) == 2 and all(same(a, b) for a, b in zip(m.folds, more.folds)) and not same(m.transport, more.transport)
    told = make(trained=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)), again=True, transport=HP["transport"] | dict(told=True))
    told.fit(train, val)  # the ablation has a wider input than the transport that was saved
    assert told.transport.told and same(m.renderer, told.renderer) and len(told.predict(val.inputs)) == 3
    none = make(trained=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)), decode=HP["decode"] | dict(steps=0))
    none.fit(train, val)
    assert [len(y) for y in none.predict(val.inputs)] == [len(y) for y in out]


def test_the_ablations_run(run):
    make, train, val = run
    plain = HP["decode"] | dict(shape=0.0, choose="draw", signer="draw", clear=False, cut=None, meet=None, hold=None)
    for kw in (dict(told=dict(evidence=False, signer=False), transport=None), dict(renderer=HP["renderer"] | dict(read=False), transport=None, decode=plain)):
        m = make(**kw)
        m.fit(train, val)
        assert len(m.predict(val.inputs)) == 3 and m.transport is None
    told = make(transport=HP["transport"] | dict(told=True))
    told.fit(train, val)
    assert told.transport.told and all(np.isfinite(y).all() for y in told.predict(val.inputs))


def test_corpora_learn_together_and_each_has_its_checkpoint(run):
    make, train, val = run
    m = make(together=["toy2"])
    m.cfg["method_name"] = "decide_average_transport"
    m.fit(train, val)
    (o,) = m.others
    assert o.corpus == "toy2" and m.renderer.blocks is o.renderer.blocks and m.renderer.name is not o.renderer.name
    assert all(a.blocks is b.blocks for a, b in zip(m.folds, o.folds, strict=True)) and m.transport and not o.transport and o.law["price"].shape == (2, 3)
    out = m.predict(val.inputs)
    m.save()
    run_dir = str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT))
    again = make(trained=run_dir)
    again.fit(train, val)
    assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(out, again.predict(val.inputs)))
    second = make(trained=run_dir, again=True)
    second.cfg["data"] = dict(source="toy2", root=".")
    second.fit(train, val)
    assert torch.equal(second.renderer.name.weight, o.renderer.name.weight) and second.transport and len(second.predict(val.inputs)) == 3


def test_one_flow_can_draw_everything(run):
    make, train, val = run
    draw = dict(renderer=HP["renderer"] | dict(draw=True), transport=None)
    with pytest.raises(ValueError):
        make(renderer=draw["renderer"]).fit(train, val)
    m = make(**draw)
    m.fit(train, val)
    out = m.predict(val.inputs)
    assert all(np.isfinite(y).all() and y.shape[1] == POSE for y in out)
    m.save()
    for decode, same in ((dict(), True), (dict(seed=1), False), (dict(guide=2.0), False)):
        again = make(trained=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)), decode=HP["decode"] | decode, **draw)
        again.fit(train, val)
        assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(out, again.predict(val.inputs))) == same, decode
