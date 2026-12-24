"""Unit tests of methods/plan_render_refine: warping, time line, state losses, sign alignment, length, decoding."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from methods.plan_render_refine.clips import END, START, WHOLE, Clips, buckets, signers, steady
from methods.plan_render_refine.content import content_spans, content_words
from methods.plan_render_refine.layers import ema_update, smooth, velocity
from methods.plan_render_refine.losses import JOINT, render_losses
from methods.plan_render_refine.method import Method, plan_kind, restore
from methods.plan_render_refine.names import RARE, nameless, resolve, write_names
from methods.plan_render_refine.refiner import Refiner, integrate, rejoin, sample, spread, to_time_line
from methods.plan_render_refine.renderer import ARM, LEFT, POSE, RIGHT, Renderer, export, layout, settle, slower
from methods.plan_render_refine.sentence import ClipLength
from methods.plan_render_refine.shapes import HandShapes
from methods.plan_render_refine.signs import SignReader, align, collate, sign_windows, stretch
from methods.plan_render_refine.transport import PARTS, Transport, carry, levels, transport_losses
from methods.plan_render_refine.warping import monotone_map, paths, sample_at, warping_path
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


def test_warping_path_matches_the_evaluator():
    rng = np.random.default_rng(0)
    for k in range(60):
        n, m = rng.integers(2, 40, 2)
        c = rng.random((n, m)) if k % 2 else rng.integers(0, 3, (n, m)).astype(float)  # ties too
        for a, b in zip(warping_path(c), dtw_path(c)):
            assert np.array_equal(a, b)


def test_layout_covers_the_clip_in_order():
    ld = torch.tensor([[0.0, 1.0, 0.5, 0.0], [0.2, 0.1, 0.0, 0.0]])
    item = torch.tensor([[True] * 4, [True, True, True, False]])
    a, e, own, mask = layout(ld, item, torch.tensor([40, 21]), 40)
    assert mask.sum(1).tolist() == [40, 21]
    assert a[0, 0] == 0 and e[0, 3] == 40 and e[1, 2] == 21
    for b, n in enumerate((40, 21)):
        o = own[b, :n]
        assert (o[1:] >= o[:-1]).all() and set(o.tolist()) == set(range(int(item[b].sum())))


def batch(arms, frames=(24, 17)):
    torch.manual_seed(1)
    t = max(frames)
    x = torch.randn(2, t, POSE)
    mask = torch.arange(t)[None] < torch.tensor(frames)[:, None]
    ok = torch.ones(2, t, 2, dtype=torch.bool)
    ok[0, 5:12, 0] = False
    flat = torch.randn(POSE)
    x[0, 5:12, LEFT] = flat[LEFT]
    body, hands = fake_joints(x)
    y = torch.cat((x, torch.where(ok, -30.0, 30.0)), -1)
    if arms:
        y = torch.cat((y, x[..., ARM[0]], x[..., ARM[1]]), -1)
    return dict(x=x, body=body, hands=hands, ok=ok, mask=mask), y, flat


@pytest.mark.parametrize("arms", [False, True])
def test_perfect_output_has_no_loss(arms):
    B, y, flat = batch(arms)
    loss = render_losses(fake_joints, y, B, flat)
    for k in ("pose", "joint", "choice", "state"):
        assert float(loss[k]) == pytest.approx(0, abs=1e-4), k


def test_each_state_learns_from_its_own_frames():
    B, y, flat = batch(True)
    y = (y + 0.1).requires_grad_()  # the path stays on the diagonal
    loss = render_losses(fake_joints, y, B, flat)
    (loss["pose"] + loss["joint"]).backward()
    g = y.grad[0]
    assert g[5:12, LEFT].abs().max() == 0  # the signing hand never learns the constant pose
    assert g[5:12, POSE + 2 : POSE + 14].abs().max() > 0 and g[:5, POSE + 2 : POSE + 14].abs().max() == 0
    assert g[5:12, ARM[0]].abs().max() == 0 and g[:5, ARM[0]].abs().max() > 0
    assert len({j for s in JOINT for j in s}) == 6


def test_settle_and_export_follow_the_state():
    B, y, flat = batch(True)
    y[0, :, POSE + 2 : POSE + 14] = 7.0
    y[0, :, POSE] = torch.where(torch.arange(24) >= 12, 30.0, -30.0)
    x, gone = settle(y, B["mask"], flat)
    assert torch.allclose(x[0, 12:, ARM[0]], torch.tensor(7.0))  # the arm is down by the time the hand goes
    assert torch.allclose(x[0, :8, ARM[0]], y[0, :8, ARM[0]]) and gone[0, :, 0].tolist() == [0.0] * 12 + [1.0] * 12
    out = export(x, gone, [24, 17], flat)
    assert [o.shape for o in out] == [(24, POSE), (17, POSE)]
    assert np.allclose(out[0][12:, 30:75], flat[30:75].numpy()) and np.allclose(out[0][:12, 30:75], y[0, :12, 30:75].numpy())
    mixed, p = settle(torch.cat((y[..., :POSE], 0 * y[..., POSE : POSE + 2], y[..., POSE + 2 :]), -1), B["mask"], flat, None)
    assert torch.allclose(mixed[0, :, ARM[0]], (y[0, :, ARM[0]] + 7) / 2) and p[0].eq(0.5).all()


def test_sign_windows_find_the_signs():
    lp = np.full((20, 4), np.log(0.02))
    lp[:, 0] = np.log(0.94)
    for k, t in ((2, 4), (1, 10), (3, 15)):
        lp[t - 1 : t + 2] = np.log(0.02)
        lp[t - 1 : t + 2, k] = np.log(0.94)
    w = sign_windows(lp, [2, 1, 3], 80)
    assert [a <= 4 * t + 2 < b for (a, b), t in zip(w, (4, 10, 15))] == [True] * 3
    assert all(q[1] == r[0] for q, r in zip(w, w[1:]))
    assert sign_windows(lp[:2], [2, 1, 3], 8) is None
    clips = [torch.randn(n, 81) for n in (40, 64)]
    for z, y in zip(align(SignReader(5), clips, [[1, 2], []]), ([1, 2], [])):
        assert [g for g, *_ in z] == y


def test_reader_batches():
    clips = [torch.randn(n, 3) for n in (20, 31, 7)]
    x, mask = collate(clips)
    assert x.shape == (3, 31, 3) and mask.sum(1).tolist() == [20, 31, 7] and all(torch.equal(a[: len(c)], c) for a, c in zip(x, clips))
    y = stretch(x, torch.tensor([20, 31, 7]), torch.tensor([25, 26, 16]))
    for a, c, m in zip(y, clips, (25, 26, 16)):
        assert torch.allclose(a[:m], F.interpolate(c.T[None], size=m, mode="linear", align_corners=True)[0].T, atol=1e-5)
        assert torch.equal(a[m:], c[-1:].expand(len(a) - m, 3))
    x, mask = collate(clips, np.random.default_rng(0))
    assert x.shape[:2] == mask.shape and mask.any(1).all() and mask[2].sum() == 16 and not x[~mask].any()


def test_length_predictor_recovers_a_simple_rule():
    rng = np.random.default_rng(0)
    words = rng.integers(3, 30, 400)
    texts = ["wort " * int(w) + str(k) for k, w in enumerate(words)]
    x = np.concatenate((rng.normal(size=(400, 8)), np.stack((np.log(words), np.log(words), words / 20, words / 20, 0 * words), 1)), 1)
    n = 12.0 * words * np.exp(rng.normal(0, 0.05, 400))
    p = np.array(ClipLength().fit(x[:300], n[:300], texts[:300])(x[300:]))
    assert np.corrcoef(p, n[300:])[0, 1] > 0.97 and abs(p.sum() / n[300:].sum() - 1) < 0.03


def clips(windows=True):
    rng = np.random.default_rng(0)
    n = [44, 60, 52, 48]
    c = Clips([rng.normal(size=(k, POSE)).astype(np.float32) for k in n], ["a", "b", "c", "d"], ["s1", "s2", "s1", "s1"], fake_joints, lambda x: x, "cpu")
    c.set_items([[("A", 5, 20), ("B", 20, k - 6)] for k in n] if windows else None)
    return c


def test_batches_keep_signs_on_their_frames():
    c = clips()
    assert c.vocab == sorted(["A", "B", START, END]) and c.share.tolist() == [0.75, 0.25]
    b = c.batch(np.arange(4), np.random.default_rng(0), stretch=0.0)
    assert torch.allclose(b["x"][1, :60], c.x[44:104], atol=1e-5) and b["mask"].sum(1).tolist() == [44, 60, 52, 48]
    names = [c.vocab[g] for g in b["g"][0].gather(0, b["own"][0, :44]).tolist()]
    assert names[:5] == [START] * 5 and names[5:20] == ["A"] * 15 and names[20:38] == ["B"] * 18 and names[38:] == [END] * 6
    s = c.batch(np.arange(4), np.random.default_rng(3), stretch=0.2)
    assert (s["frames"] != torch.tensor([44, 60, 52, 48])).any() and (s["e"] - s["a"])[s["item"]].min() >= 1
    assert sorted(np.concatenate([next(buckets(c, 2, np.random.default_rng(1))) for _ in range(1)]).tolist()) != []
    assert clips(False).vocab == sorted([START, WHOLE, END])


def test_networks_run_and_the_flow_starts_at_the_render():
    c = clips()
    b = c.batch(np.arange(4), np.random.default_rng(0))
    net = Renderer(len(c.vocab), 2, 32, 1, 4, 0.0, arms=True, text=16)
    h, ld = net.encode(b["g"], b["item"].float(), b["item"], b["signer"])
    line = layout(ld, b["item"], b["frames"], b["mask"].shape[1])
    memory, meaning = net.read(torch.randn(4, 5, 16), torch.ones(4, 5, dtype=torch.bool), b["frames"])
    assert meaning is None
    y = net(h, *line, b["signer"], memory)
    assert y.shape == (4, b["mask"].shape[1], POSE + 26)
    x, p = settle(y, b["mask"], torch.zeros(POSE))
    ref = to_time_line(fake_joints, x, b)
    sigma = spread(x[b["mask"]], ref["x"][b["mask"]], ref["ok"][b["mask"]], size=50)
    assert sigma.shape == (POSE,) and (sigma > 0).all()
    flow = Refiner(len(c.vocab), 2, 32, 1, 4, 0.0)
    h, _ = flow.encode(b["g"], b["item"].float(), b["item"], b["signer"])
    z = sample(flow, h, line, b["signer"], x, p, sigma, steps=3, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(z, x, atol=1e-5)  # the last layer starts at zero: no change to the render
    torch.nn.init.normal_(flow.post[-1].weight, std=0.1)
    gone = torch.zeros_like(p)
    gone[:, 20:30, 0] = 1
    z = sample(flow, h, line, b["signer"], x, gone, sigma, steps=3)
    assert torch.allclose(z[:, 20:30][..., ARM[0]], x[:, 20:30][..., ARM[0]]) and not torch.allclose(z[:, 20:30][..., ARM[1]], x[:, 20:30][..., ARM[1]])
    z = sample(flow, h, line, b["signer"], x, torch.zeros_like(p), sigma, steps=3)
    for k, n in enumerate(b["frames"].tolist()):  # new movement around the rendered posture
        assert torch.allclose(z[k, :n].mean(0), x[k, :n].mean(0), atol=1e-4) and not torch.allclose(z[k, :n], x[k, :n], atol=1e-2)


def test_the_flow_keeps_the_spread_of_the_data():
    """for normal data the best prediction and the end of the flow are known: noise e ends at s * e"""
    e = torch.randn(4000, 1, generator=torch.Generator().manual_seed(0))
    for s in (0.3, 1.0, 3.5):
        end = integrate(lambda x, t, v=s * s: t * v / (t * t * v + (1 - t) ** 2) * x, e, 25)
        assert end.std() / e.std() == pytest.approx(s, rel=0.04)
    assert torch.equal(integrate(lambda x, t: x + 1 - t, e, 1), e + 1)


def test_hand_shapes_are_found_and_chosen():
    gen = torch.Generator().manual_seed(0)
    real, true = torch.randn(3, 90, generator=gen), torch.arange(3).repeat_interleave(40)
    x = torch.randn(120, POSE, generator=gen)  # the arms move, the hands hold one of three shapes
    x[:, 30:120] = real[true] + 0.02 * torch.randn(120, 90, generator=gen)
    ok = torch.ones(120, 2, dtype=torch.bool)
    ok[::7, 0] = False
    h = HandShapes(fake_joints, 3).fit(x, ok)
    k = h.classes(x)
    for s in (0, 1):  # every shape has a class of its own, and its pose is a real frame
        assert len({(int(a), int(b)) for a, b in zip(true, k[:, s])}) == 3
        assert all((h.pose[s, k[i, s]] - x[:, 30 + 45 * s : 75 + 45 * s]).abs().amax(-1).min() == 0 for i in (0, 50, 100))
    score = torch.zeros(1, 40, 2, 3)
    score[0, :20, :, 0], score[0, 20:, :, 1] = 2.0, 2.0
    seen = torch.ones(1, 40, 2, dtype=torch.bool)
    seen[0, 16:24, 0] = False
    f = h.fingers(score, seen)[0]
    assert torch.allclose(f[:16], torch.cat((h.pose[0, 0], h.pose[1, 0])).expand(16, -1)) and torch.allclose(f[24:], torch.cat((h.pose[0, 1], h.pose[1, 1])).expand(16, -1))
    assert f[16:24, :45].eq(0).all()  # nothing leaks out of frames without a hand, and the seen hand changes smoothly
    assert (f[1:, 45:] - f[:-1, 45:]).norm(dim=-1).max() < 0.4 * (h.pose[1, 1] - h.pose[1, 0]).norm()
    again = HandShapes(fake_joints, state=h.state())
    assert again.k == 3 and torch.equal(again.classes(x), k)


def test_shaking_goes_and_movement_stays():
    t = np.arange(100)[:, None] * np.ones((1, POSE))
    slow, shake, seen = np.sin(2 * np.pi * 0.06 * t), 0.3 * np.sin(2 * np.pi * 0.45 * t), np.ones((100, 2), bool)
    seen[40:44, 0] = False
    x = (slow + shake).astype(np.float32)
    x[40:44, LEFT] = 9.0
    y = steady(x, seen, 0.24)
    assert (y[40:44, LEFT] == 9).all()  # a lost hand keeps its constant pose and does not leak into its neighbours
    use = np.ones((100, POSE), bool)
    use[36:48, LEFT] = use[:8] = use[-8:] = False
    assert np.abs(y - slow)[use].max() < 0.06 and np.abs(y - slow)[34:40, LEFT].max() < 0.7
    assert steady(x, seen, 0) is x and steady(x[:10], seen[:10], 0.24).shape == (10, POSE)
    seen[:, 0] = False
    assert np.isfinite(steady(x, seen, 0.24)).all()


def test_the_spread_ignores_hands_that_were_not_seen():
    base, x, ok = torch.zeros(90, POSE), torch.full((90, POSE), 0.3), torch.ones(90, 2, dtype=torch.bool)
    x[:40, LEFT], ok[:40, 0] = 9.0, False
    assert torch.allclose(spread(base, x, ok, size=32), torch.full((POSE,), 0.3))


@pytest.mark.parametrize("folds,kind", [(0, "sample"), (2, "sample"), (2, "transport")])
def test_the_refiner_learns_on_renderings_of_every_clip(monkeypatch, folds, kind):
    c, m = clips(), Method.__new__(Method)
    c.texts = ["a", "b", "a", "c"]
    m.dev, m.plan, m.vocab, m.signers, m.share, m.flat, m._joints = "cpu", "gloss", c.vocab, c.signers, c.share, torch.zeros(POSE), fake_joints
    m.ctx = type("C", (), {"seed": 0})()
    m.hparams = dict(refiner=dict(kind=kind, folds=folds, own=0.5, batch=2, steady=0.24), renderer=dict(predicted_plans=1.0), decode=dict(share_power=0.5, certain=True, gain=1.0, cut=0.2, shape=0.7))
    m.shapes = HandShapes(fake_joints, 4).fit(c.x, c.ok)
    taught, shown = [], []

    def train(clips, unseen, ids, part, name):
        net = Renderer(len(c.vocab), 2, 32, 1, 4, 0.0, shapes=4).eval()
        net.post[-1].bias.data[POSE : POSE + 2] = -9.0  # both hands in sight, all else zero
        net.seen = {c.texts[i] for i in ids}
        taught.append((net.seen, part))
        return net

    def render(net, plans, texts, n, who, hp, own=m._render):
        assert net is m.renderer if folds == 0 else not net.seen & set(texts)  # other folds: only sentences that are new to them
        shown.extend(zip(texts, plans, [len(who)] * len(texts)))
        return own(net, plans, texts, n, who, hp)

    m.renderer = train(c, {}, range(4), 1.0, "final")
    taught.clear()
    monkeypatch.setattr(m, "_train_renderer", train, raising=False)
    monkeypatch.setattr(m, "_render", render, raising=False)
    p = m._renderings(c, {"b": (["B"], [0.4])})
    assert len(taught) == folds and all(k == 0.5 for _, k in taught)
    assert sorted(t for t, *_ in shown) == sorted(p.texts) == ["a", "a", "b", "c"]
    for t, (g, q), k in shown:  # the planner's plan where there is one, taken as certain
        assert (g == ["B"] if t == "b" else g == ["A", "B"]) and q == [1.0] * len(g) and k in (1, 2)
    b = p.batch(np.arange(4), np.random.default_rng(0), stretch=0.0)
    assert b["base"].shape == b["x"].shape and b["gone"].shape == b["ok"].shape and p.vocab == c.vocab
    assert sorted(p.len.tolist()) == [44, 48, 52, 60] and all(int(s) in (0, 1, 2) for s in p.signer)
    k = p.texts.index("b")
    fingers = b["base"][..., 30:120]
    if kind == "sample":  # the fingers as rendered: this flow exchanges signs, so it must not see the shapes of the reference
        assert fingers.eq(0).all()
    else:  # the shapes of the reference, as far as the decoding takes them, so that the transport learns to keep them
        want = m.shapes.fingers(F.one_hot(m.shapes.classes(b["x"].flatten(0, 1)).view(*b["mask"].shape, 2), 4).float(), (b["ok"] > 0) & (b["gone"] < 0.5) & b["mask"][..., None])
        inner = b["mask"] & (torch.arange(b["mask"].shape[1]) < b["frames"][:, None] - 1)
        assert torch.allclose(fingers[inner], 0.7 * want[inner], atol=1e-4) and fingers.abs().max() > 0.1
    assert [q[0] for q in p.items[k]] == [START, "B", END] and torch.equal(b["base"][k, : p.len[k]], p.more["base"][p.off[k] : p.off[k + 1]])


def test_slower_is_a_low_pass_that_keeps_the_mean():
    t, mask = torch.arange(200) / 25, torch.arange(200)[None] < torch.tensor([[200], [150]])

    def left(hz):
        x = torch.sin(2 * np.pi * hz * t)[None, :, None].expand(2, 200, 3) + 5
        y = slower(x, mask, 1.0)
        assert y[1, 150:].eq(0).all() and torch.allclose(y[:, 40:110].mean(1), x[:, 40:110].mean(1), atol=0.1)
        return float(y[0, 40:110].std() / x[0, 40:110].std())

    assert left(0.1) > 0.97 and left(1.0) == pytest.approx(0.5, abs=0.02) and left(3.0) < 0.02
    x = torch.randn(2, 200, 3)
    y = slower(x, mask, 0)  # the mean of the clip, where there is a clip
    assert torch.allclose(y[1, :150], x[1, :150].mean(0).expand(150, 3), atol=1e-5) and y[1, 150:].eq(0).all()
    assert torch.allclose(slower(torch.full((1, 9, 2), 3.0), mask[:1, :9], 0.5), torch.full((1, 9, 2), 3.0))  # shorter than the filter


def test_a_word_without_an_entry_still_has_its_meaning():
    torch.manual_seed(0)
    net = Renderer(3, 1, 32, 1, 4, 0.0, text=16, words=True).eval()
    states, own = torch.randn(2, 5, 16), torch.zeros(2, 4, 5)
    own[0, 1, 1], own[1, 1, 3] = 1, 1  # the same unknown word entry, different tokens
    memory, meaning = net.read(states, torch.ones(2, 5, dtype=torch.bool), torch.tensor([20, 20]), own)
    assert meaning.shape == (2, 4, 32)
    sign, item = torch.full((2, 5), 3), torch.ones(2, 5, dtype=torch.bool)
    h, _ = net.encode(sign, item.float(), item, torch.zeros(2, dtype=torch.long), meaning)  # padded to the longer plan
    g, _ = net.encode(sign, item.float(), item, torch.zeros(2, dtype=torch.long))
    assert not torch.allclose(h[0], h[1]) and torch.allclose(g[0], g[1])


def test_a_text_is_rendered_as_the_weighted_mean_of_the_signers():
    c, m = clips(), Method.__new__(Method)
    m.dev, m.plan, m.vocab, m.signers, m.share, m.flat, m.refiner = "cpu", "gloss", c.vocab, ["a", "b"], np.array([0.8, 0.2]), torch.zeros(POSE), None
    m.hparams = dict(decode=dict(share_power=0.5))
    m.renderer = Renderer(len(c.vocab), 2, 32, 1, 4, 0.0).eval()
    torch.nn.init.normal_(m.renderer.post[-1].weight, std=0.1)
    torch.nn.init.zeros_(m.renderer.dur[-1].weight)  # the same time line for everybody
    hp = dict(signer="share", certain=True, gain=0.0, cut=None, refine_steps=0, slow=0)
    args = [(c.vocab[2:4], [0.5, 0.9]), (c.vocab[3:4], [0.7])], ["", ""], [24, 17]
    with torch.no_grad():
        x, a, b = (m._decode(*args, hp | dict(signer=k), None)[0] for k in ("share", "a", "b"))
    w = 0.8**0.5 / (0.8**0.5 + 0.2**0.5)
    free = [k for k in range(POSE) if k not in ARM[0] + ARM[1]]  # the arms follow the mean probability of rest
    assert torch.allclose(x[..., free], (w * a + (1 - w) * b)[..., free], atol=1e-5) and not torch.allclose(a, b)


def test_several_renderers_are_shown_as_their_mean(monkeypatch):
    c, m = clips(), Method.__new__(Method)
    m.dev, m.plan, m.vocab, m.signers, m.share, m.flat, m.refiner = "cpu", "gloss", c.vocab, ["a", "b"], np.array([0.5, 0.5]), torch.zeros(POSE), None
    m.hparams, m.ctx = dict(decode=dict(share_power=0.5), renderer=dict(nets=3)), type("C", (), {"seed": 0})()
    asked = []

    def train(clips, unseen, name, turn):
        torch.manual_seed(turn)
        net = Renderer(len(c.vocab), 2, 32, 1, 4, 0.0).eval()
        torch.nn.init.normal_(net.post[-1].weight, std=0.1)
        torch.nn.init.zeros_(net.dur[-1].weight)
        asked.append((name, turn))
        return net

    monkeypatch.setattr(m, "_train_renderer", train, raising=False)
    first = train(c, {}, "render", 0)
    m._train_renderers(c, {}, [first])  # one is there already, two are missing
    assert asked[1:] == [("render2", 1), ("render3", 2)] and m.renderer is first and len(m.more) == 2
    hp, nets = dict(signer="share", certain=True, gain=0.0, cut=None, refine_steps=0, slow=0), [m.renderer, *m.more]
    args = [(c.vocab[2:4], [0.5, 0.9])], [""], [24]
    with torch.no_grad():
        x = m._decode(*args, hp, None)[0]
        one = []
        for net in nets:
            m.renderer, m.more = net, []
            one.append(m._decode(*args, hp, None)[0])
    free = [k for k in range(POSE) if k not in ARM[0] + ARM[1]]
    assert torch.allclose(x[..., free], (sum(one) / 3)[..., free], atol=1e-5) and not torch.allclose(one[0], one[1])


def test_restore_gives_back_the_amplitude_of_one_signer():
    t = torch.linspace(0, 12, 50)
    a, b = torch.sin(t)[None, :, None].expand(1, 50, POSE + 2), torch.sin(t + 2.0)[None, :, None].expand(1, 50, POSE + 2)
    mask = torch.ones(1, 50, dtype=torch.bool)
    flat, full = restore([a, b], [0.5, 0.5], mask, 0.0), restore([a, b], [0.5, 0.5], mask, 1.0)
    assert flat[..., 0].std() < 0.7 * a[..., 0].std()
    assert full[..., 0].std() == pytest.approx(float(a[..., 0].std()), rel=0.05)
    assert torch.equal(full[..., POSE:], flat[..., POSE:])  # probabilities are not stretched


def test_content_words_are_a_plan_without_gloss():
    pytest.importorskip("nltk")
    assert content_words("und nun die wettervorhersage für morgen donnerstag den vierten april .", "de_DE") == ["nun", "wettervorhersag", "morg", "donnerstag", "viert", "april"]
    assert content_words("We don't want the ball to go down, down.", "en_XX") == ["not", "want", "ball", "go", "down"]
    assert content_words("der die das", "de_DE") == []
    with pytest.raises(ValueError):
        content_words("un texte", "fr_XX")
    for text, lang in (("Wir haben's: viel Regen im Süden.", "de_DE"), ("I don\u2019t think John's ball isn't there", "en_XX")):
        for w, a, b in content_spans(text, lang):
            assert w[0] == text.lower()[a] and b > a  # every word knows where it stands in the sentence


def test_chinese_content_words():
    pytest.importorskip("jieba")
    assert content_words("今天没吃早饭，我想去超市买点面包。", "zh_CN")[0] == "今天"
    assert not set("，。的了") & set(content_words("我把我的包落在宾馆房间里了。", "zh_CN"))


def test_unknown_words_leave_the_plan():
    pytest.importorskip("nltk")
    m = Method.__new__(Method)
    m.plan, m.lang, m.vocab, m.dev = "words", "de_DE", [START, END, "reg", "tag"], "cpu"
    m.hparams = dict(names=dict(meaning=False))
    plans = m._plans(["am tag etwas nebel und regen", "nebel"])
    assert plans == [(["tag", "reg"], [1.0, 1.0]), ([""], [1.0])]
    g, p, item = m._fill(plans)
    assert g.tolist() == [[0, 3, 2, 1], [0, 4, 1, 4]] and item.sum(1).tolist() == [4, 3] and p[1, 1] == 1  # 4 = unknown sign
    m.hparams["names"]["meaning"] = True  # known by their meaning, unknown words stay
    assert m._plans(["am tag nebel und regen"])[0][0] == ["tag", "nebel", "reg"]


def artificial_corpus():
    """a sign is a bump on its own channel; "c" is always signed last, "the" is never signed, "large" is signed like "a" """
    rng, letters = np.random.default_rng(0), ["a", "b", "c", "d", "e", "f"]
    clips, texts, words, signed = [], [], [], []
    for k in range(240):
        p = [letters[j] for j in rng.choice(6, 3, replace=False)]
        q = sorted(p, key=lambda w: w == "c")
        x = 0.05 * torch.randn(72, 81)
        for i, w in enumerate(q):
            x[24 * i + 4 : 24 * i + 20, letters.index(w)] += 3.0
        said = ["large" if w == "a" and k % 4 == 0 else w for w in p] + ["the"] * (k % 2) + ["once"] * (k == 1)
        clips, texts, words, signed = [*clips, x], [*texts, f"{k} " + " ".join(said)], [*words, said], [*signed, q]
    return clips, texts, words, signed


def counting_reader(clips, labels, signs, **kw):
    """stands in for the trained network: every name listens to the channel that its clips share"""
    act, has = torch.stack([x[:, :8].amax(0) for x in clips]), torch.zeros(len(clips), signs)
    for i, q in enumerate(labels):
        has[i, [k - 1 for k in q]] = 1
    use = has.sum(1) > 0
    act, has = act[use], has[use]
    d = has.T @ act / has.sum(0).clamp_min(1)[:, None] - (1 - has).T @ act / (1 - has).sum(0).clamp_min(1)[:, None]
    gap, channel = d.max(1)

    def net(x, mask):
        z = torch.zeros(len(x), x.shape[1] // 4, signs + 1)
        z[..., 0] = 1
        z[..., 1:] = torch.where(gap > 1, 2 * x[:, 2::4][..., channel], torch.tensor(-3.0))
        return z.log_softmax(-1), mask.sum(1) // 4

    return net


def test_the_data_name_their_own_signs(monkeypatch):
    clips, texts, words, signed = artificial_corpus()
    monkeypatch.setattr("methods.plan_render_refine.names.train_reader", counting_reader)
    vocab = sorted({w for s in words for w in s})
    states = {w: np.eye(len(vocab))[i] for i, w in enumerate(vocab)}
    says = []
    names, asks, rounds = write_names(clips, texts, words, states, folds=2, log=says.append)
    spoken = [[w for w in s if w not in ("the", "once")] for s in words]
    assert np.mean([a == b for a, b in zip(spoken, signed)]) < 0.7
    assert np.mean([a == b for a, b in zip(names, signed)]) > 0.95  # the order, the synonym and the silent word are found
    assert max(asks["large"], key=asks["large"].get) == "a" and "the" not in asks
    assert rounds == 1 and "after 2 rounds" in says[-1]  # the second round does not help and is not kept


def test_the_kind_of_plan_follows_from_the_data():
    assert plan_kind("auto", ["a", "a", "a", "b"]) == "self" and plan_kind("auto", ["a", "a", "b", "c"]) == "words"
    assert plan_kind("gloss", ["a", "b"]) == "gloss"


def test_nameless_signs_get_the_words_behind_them():
    asks = {"big": {"large": 0.8, RARE: 0.1}, "zebra": {RARE: 0.6, "horse": 0.2}, "dog": {"dog": 0.9}}
    assert nameless(["big", "zebra", "dog", "quagga"], asks) == ["zebra", "quagga"]  # one word has never been seen
    assert resolve(["large", RARE, RARE, RARE], ["big", "zebra", "dog", "quagga"], asks) == ["large", "zebra", "quagga"]
    m = Method.__new__(Method)
    m.lang, m.words = "en_XX", type("S", (), {"asks": asks})()
    assert m._resolved("a big zebra", ([RARE, "large"], [0.5, 0.9])) == (["zebra", "large"], [0.5, 0.9])
    assert m._resolved("a big dog", ([RARE], [0.5])) == ([""], [1.0])


def test_helpers():
    x = torch.arange(10.0)[None, :, None].expand(1, 10, 2)
    m = torch.arange(10)[None] < 8
    assert torch.allclose(smooth(x, m, 3)[0, 1:7], x[0, 1:7]) and smooth(x, m, 3)[0, 8:].abs().sum() == 0
    assert velocity(x)[0, :9].eq(1).all() and velocity(x)[0, 9].eq(0).all()
    c = torch.cdist(x.double(), x.double())
    f = monotone_map(*paths(c, [8], [8]), m)
    assert torch.allclose(sample_at(x, f)[0, :8], x[0, :8], atol=0.6) and (f[0, 1:8] >= f[0, :7]).all()
    assert signers("csl", ["S000020_P0007_T00"], ".") == ["0007"] and signers("how2sign", ["abc_3-8-rgb_front"], ".") == ["8"]


def test_the_mean_of_the_last_weights():
    net, ema = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    for it in range(1, 11):  # weights 1 ... 10, the last four are averaged
        net.weight.data.fill_(it)
        ema_update(ema, net, it, last=it - 6)
        assert ema.weight.item() == pytest.approx(it if it <= 7 else np.mean(range(7, it + 1)))


def test_transport_keeps_the_parts_apart_and_starts_at_the_rendering():
    torch.manual_seed(0)
    assert sorted(PARTS[0] + PARTS[1]) == list(range(POSE))
    net = Transport(32, 2, 4, window=3, drop=0.0).eval()
    base, mask = torch.randn(2, 40, POSE), torch.arange(40)[None] < torch.tensor([[40], [30]])
    gone, sigma, args = torch.zeros(2, 40, 2), torch.ones(POSE), (torch.full((2,), 0.3),)
    assert torch.allclose(net(base, gone, mask, *args), base)  # the last layers start at zero
    assert torch.allclose(carry(net, base, gone, mask, sigma, 0.0, 3), base, atol=1e-5)
    for s in net.streams:
        torch.nn.init.normal_(s.out[-1].weight, std=0.1)
    y = net(base, gone, mask, *args)
    for u, v in (PARTS, PARTS[::-1]):  # neither part sees the other one, and nobody sees far
        x = base.clone()
        x[..., v] += 1
        assert torch.allclose(net(x, gone, mask, *args)[..., u], y[..., u]) and not torch.allclose(net(x, gone, mask, *args)[..., v], y[..., v] + 1, atol=1e-3)
    x = base.clone()
    x[:, 36:] += 1
    assert torch.allclose(net(x, gone, mask, *args)[:, :8], y[:, :8], atol=1e-5) and not torch.allclose(net(x, gone, mask, *args)[0, 30:36], y[0, 30:36], atol=1e-3)
    gone[:, 10:20, 1] = 1
    x = base.clone()
    x[:, 12:18, RIGHT] += 5  # what a hand out of sight shows is not read
    assert torch.allclose(net(x, gone, mask, *args)[:, :10], net(base, gone, mask, *args)[:, :10], atol=1e-5)
    z = carry(net, base, gone, mask, sigma, 0.2, 3, torch.Generator().manual_seed(0))
    assert torch.allclose(z[:, 12:18][..., ARM[1]], base[:, 12:18][..., ARM[1]]) and not torch.allclose(z[:, 12:18][..., ARM[0]], base[:, 12:18][..., ARM[0]])
    for k, n in enumerate((40, 30)):
        assert torch.allclose(z[k, :n, 30:75].mean(0), base[k, :n, 30:75].mean(0), atol=1e-4) and not torch.allclose(z[k, :n], base[k, :n], atol=1e-2)


def test_steps_can_stand_at_their_own_time_of_the_flow():
    torch.manual_seed(0)
    s = Transport(32, 3, 4, window=3, drop=0.0).eval().streams[0]
    for w in (s.out[-1].weight, *(b.ad.weight for b in s.blocks)):
        torch.nn.init.normal_(w, std=0.1)
    x, gone, mask, t = torch.randn(2, 40, POSE), torch.zeros(2, 40, 2), torch.ones(2, 40, dtype=torch.bool), torch.tensor([0.3, 0.8])
    y = s(x, gone, mask, t)
    assert torch.allclose(y, s(x, gone, mask, t[:, None].expand(-1, 20)))  # one time for all
    own = t[:, None].repeat(1, 20)
    own[:, 15] = 0.0
    z = s(x, gone, mask, own)
    assert torch.allclose(z[:, :8], y[:, :8], atol=1e-5) and not torch.allclose(z[:, 28:34], y[:, 28:34], atol=1e-3)
    t = levels(4000, 20, 0.25)
    assert 0.3 < (t != t[:, :1]).float().mean() < 0.45 and max(len(q.unique()) for q in t) == 2  # 2 x .25 x .75
    t = levels(5, 20, 0)
    assert torch.equal(t, t[:, :1].expand(-1, 20)) and len(t.unique()) == 5


@pytest.mark.parametrize("second", [0.25, 0])
def test_the_transport_learns(second):
    torch.manual_seed(0)
    B, m = batch(False)[0], Method.__new__(Method)
    n = B["x"].shape[1] // 4 * 4
    B = {k: v[:, :n] if v.dim() > 1 and v.shape[1] > n - 1 else v for k, v in B.items()}
    B |= dict(ok=B["ok"].float(), base=torch.zeros_like(B["x"]), gone=torch.zeros(*B["ok"].shape))
    m.dev, m.sigma, m._joints = "cpu", torch.ones(POSE), fake_joints
    m.hparams = dict(refiner=dict(second=second, weights=dict(pose=1.0, joint=1.0, speed=1.0)))
    net = Transport(32, 3, 4, drop=0.0)
    opt, seen = torch.optim.Adam(net.parameters(), 3e-3), []
    for _ in range(40):
        torch.manual_seed(7)  # the same noise and times of the flow in every step
        L = list(m._carried(net, None, B, [0, 1], 0.1 * torch.randn_like(B["x"]), 1))
        assert len(L) == 2 and all(set(q) == {"pose", "joint", "speed"} for q in L)
        opt.zero_grad()
        sum(v for q in L for v in q.values()).backward()
        opt.step()
        seen.append([q["pose"].item() for q in L])
    assert (np.array(seen[-1]) < 0.7 * np.array(seen[0])).all(), (seen[0], seen[-1])  # both networks


def test_transport_losses_know_the_perfect_motion():
    B, _, _ = batch(False)
    B["ok"] = B["ok"].float()
    zero = transport_losses(fake_joints, B["x"], B, B["mask"], torch.ones(POSE))
    assert all(float(v) == pytest.approx(0, abs=1e-6) for v in zero.values())
    x = (B["x"] + 0.1).requires_grad_()
    sum(transport_losses(fake_joints, x, B, B["mask"], torch.ones(POSE)).values()).backward()
    assert x.grad[0, 5:12, LEFT].abs().max() == 0 and x.grad[0, 5:12, RIGHT].abs().max() > 0 and x.grad[1, 17:].abs().max() == 0


def test_hands_that_meet_keep_the_slow_movement_of_the_transport():
    t = torch.arange(100) / 25
    base, x, gone, mask = torch.zeros(1, 100, POSE), torch.zeros(1, 100, POSE), torch.zeros(1, 100, 2), torch.ones(1, 100, dtype=torch.bool)
    s = 0.3 * torch.cos(1.6 * t) ** 3  # slow; the hands come together twice and stay for a moment
    x[0, :, ARM[0][0]], x[0, :, ARM[1][0]], x[0, :, 0], x[0, :, ARM[0][1]] = s, -s, s, 0.3 * torch.sin(1.6 * t)

    def joints(x):  # the first channel of an arm is the place of its wrist
        body = torch.zeros(*x.shape[:-1], 12, 3)
        body[..., 5, 0], body[..., 6, 0] = x[..., ARM[0][0]], x[..., ARM[1][0]]
        return body, None

    full, split, both = (rejoin(x, base, gone, mask, *k) for k in (((0, 0, 0),), ((2, 0, 2),), ((2, 0, 2), joints, (0.12, 0.22))))
    far = (full[0, :, ARM[0][0]] - full[0, :, ARM[1][0]]).abs()
    near, away = torch.nn.functional.max_pool1d((far > 0.12).float()[None], 9, 1, 4)[0] == 0, torch.nn.functional.max_pool1d((far < 0.22).float()[None], 9, 1, 4)[0] == 0
    arms = ARM[0] + ARM[1]
    assert near.sum() > 5 and away.sum() > 20 and not torch.allclose(full[0, near][:, arms], split[0, near][:, arms], atol=0.02)
    assert torch.allclose(both[0, near][:, arms], full[0, near][:, arms], atol=1e-6) and torch.allclose(both[0, away], split[0, away], atol=1e-6)
    assert torch.equal(both[..., 0], split[..., 0])  # the trunk is not concerned


def test_the_ends_of_a_clip_stay_as_rendered():
    gen = torch.Generator().manual_seed(0)
    base, x, gone = torch.randn(2, 40, POSE, generator=gen), torch.randn(2, 40, POSE, generator=gen), torch.zeros(2, 40, 2)
    mask = torch.arange(40)[None] < torch.tensor([[40], [23]])  # the last frame of a clip is not the last of the batch
    plain, faded = (rejoin(x, base, gone, mask, (1, 0, 1), fade=k) for k in (0, 5))
    for i, n in enumerate((40, 23)):
        assert torch.allclose(faded[i, [0, n - 1]], base[i, [0, n - 1]], atol=1e-6)
        assert torch.allclose(faded[i, 5 : n - 5], plain[i, 5 : n - 5], atol=1e-6)
        share = ((faded - base)[i, 1:5] / (plain - base)[i, 1:5]).median(-1)[0]
        assert (share[1:] > share[:-1]).all() and 0 < share[0] < 0.2 and 0.8 < share[-1] < 1
    short = rejoin(x[:, :3], base[:, :3], gone[:, :3], torch.ones(2, 3, dtype=torch.bool), (1, 0, 1), fade=5)
    assert torch.isfinite(short).all()


def test_slow_movement_stays_as_rendered():
    c, m = clips(), Method.__new__(Method)
    m.dev, m.plan, m.vocab, m.signers, m.share, m.flat, m.sigma = "cpu", "gloss", c.vocab, ["a"], np.array([1.0]), torch.zeros(POSE), torch.ones(POSE)
    m.hparams = dict(decode=dict(share_power=0.5), refiner=dict(start=0.2))
    m.renderer, m.refiner = Renderer(len(c.vocab), 1, 32, 1, 4, 0.0).eval(), Transport(32, 1, 4, drop=0.0).eval()
    for z in (m.renderer.post[-1], *(s.out[-1] for s in m.refiner.streams)):
        torch.nn.init.normal_(z.weight, std=0.3)
    m.renderer.post[-1].bias.data[POSE : POSE + 2] = -30.0  # both hands in sight
    hp = dict(signer="share", certain=True, gain=0.0, cut=0.2, refine_steps=2, meet=None, fade=0)
    with torch.no_grad():
        plain, full, split = (m._decode([(c.vocab[2:4], [1.0, 1.0])], [""], [40], hp | k, torch.Generator().manual_seed(0))[0][:, :40] for k in (
            dict(refine_steps=0, slow=0), dict(slow=0), dict(slow=[2, 0, 1])))
    mask = torch.ones(1, 40, dtype=torch.bool)
    for u, hz in ((slice(0, 30), 2), (slice(30, 120), 0), (slice(120, POSE), 1)):
        new = (full - plain)[..., u]  # what the transport adds; its mean over the clip is zero already
        assert new.abs().max() > 0.05 and new.mean(1).abs().max() < 1e-4
        assert torch.allclose((split - plain)[..., u], new - slower(new, mask, hz), atol=1e-4)
    assert torch.equal(split[..., 30:120], full[..., 30:120]) and not torch.allclose(split[..., :30], full[..., :30], atol=1e-2)
