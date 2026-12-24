"""CAF-SES sign-level loss (methods/chereme_anchor_flow/ses)."""

import numpy as np
import pytest
import torch

from methods.chereme_anchor_flow.geometry import extract_chereme_state, pack_chereme_state, unpack_chereme_state
from methods.chereme_anchor_flow.ses.loss import GROUPS, STEPS, SignLoss, SignModel, group_distance, hand_seen, identity_rank, resample, set_distance, sign_features
from methods.chereme_anchor_flow.ses.reader import ctc_windows


def clip(seed, n=40, dead_left=False):
    g = torch.Generator().manual_seed(seed)
    walk = lambda *s: torch.randn(1, n, *s, generator=g).cumsum(1) * 0.004 + torch.randn(1, 1, *s, generator=g) * 0.05
    zero = torch.zeros(1, n, 2, dtype=torch.bool)
    zero[..., 0] = dead_left
    st = extract_chereme_state(walk(76, 3), walk(21, 3), walk(21, 3), zero_mask=zero)
    return pack_chereme_state(st)[0]


@pytest.fixture
def data():
    clips = [clip(i, dead_left=i == 5) for i in range(16)]
    names = [f"c{i}" for i in range(16)]
    win = [[("A", 0.0, 0.5), ("B" if i % 2 else "C", 0.5, 1.0)] for i in range(16)]
    return dict(state3d=clips, names=names), dict(windows=win, names=names, gloss=[[g for g, *_ in w] for w in win], signer=[str(i % 4) for i in range(16)])


def batch(cache, ids):
    x = torch.stack([cache["state3d"][i] for i in ids])
    return unpack_chereme_state(x), torch.ones(x.shape[:2], dtype=torch.bool)


def test_resample_hits_window_ends_and_ignores_the_rest():
    x = torch.arange(20.0)[None, :, None]
    y = resample(x, torch.tensor([0]), torch.tensor([4]), torch.tensor([10]))[0, :, 0]
    assert y[0] == 4 and y[-1] == 9 and len(y) == STEPS and bool((y.diff() > 0).all())
    two = resample(x, torch.tensor([0]), torch.tensor([18]), torch.tensor([20]))[0, :, 0]
    assert two.min() == 18 and two.max() == 19


def test_unseen_hand_gives_constant_and_no_gradient():
    x = torch.randn(1, STEPS, 48, requires_grad=True)
    e, var = torch.randn(1, STEPS, 48), torch.ones(6)
    ok = hand_seen(torch.stack((torch.zeros(1, STEPS), torch.ones(1, STEPS)), -1))
    assert ok.tolist() == [[True, True, False, True, False, True]]
    group_distance(x, e, ok, var).sum().backward()
    for name, (a, b) in GROUPS.items():
        assert bool(x.grad[..., a:b].abs().sum() > 0) == (name not in ("rot_L", "shape_L"))
    far = group_distance(x, e, torch.zeros(1, 6, dtype=torch.bool), var)
    assert far.item() == pytest.approx(1.0)


def test_reference_is_its_own_nearest_rendition(data):
    cache, win = data
    ids = [0, 1, 2]
    st, m = batch(cache, ids)
    for arm in ("set", "own"):
        l = SignLoss(arm, cache, win, torch.device("cpu"), k=4)
        l.rng = type("R", (), {"integers": lambda *_: 0})()  # no window jitter
        assert float(l.raw(st, st, m, ids)) < 1e-6
    assert float(SignLoss("mean", cache, win, torch.device("cpu"), k=4).raw(st, st, m, ids)) > 0.05


def test_set_is_never_farther_than_own(data):
    cache, win = data
    ids = [0, 1]
    gst, m = batch(cache, ids)
    st, _ = batch(cache, [7, 8])
    v = {}
    for arm in ("set", "own"):
        l = SignLoss(arm, cache, win, torch.device("cpu"), k=4)
        l.rng = type("R", (), {"integers": lambda *_: 0})()
        v[arm] = float(l.raw(st, gst, m, ids))
    assert v["set"] <= v["own"]


def test_shuffle_uses_another_gloss_and_vocab_is_from_windows(data):
    cache, win = data
    l = SignLoss("shuffle", cache, win, torch.device("cpu"), k=4)
    assert l.vocab == ["A", "B", "C"] and (l.count == [16, 8, 8]).all()
    bad = dict(win, names=win["names"][::-1])
    with pytest.raises(ValueError):
        SignLoss("set", cache, bad, torch.device("cpu"), k=4)


def test_gradient_ratio_is_calibrated_then_fixed(data):
    cache, win = data
    ids = [0, 1]
    gst, m = batch(cache, ids)
    base = torch.stack([cache["state3d"][i] for i in (7, 8)])
    l = SignLoss("set", cache, win, torch.device("cpu"), k=4, ratio=0.5, calibrate=1)
    z = base.clone().requires_grad_(True)
    st = unpack_chereme_state(z)
    ref = (st["body"] - gst["body"]).square().mean()
    out = l(st, gst, m, ids, z, ref)
    g = [torch.autograd.grad(q, z, retain_graph=True)[0].norm() for q in (out, ref)]
    assert float(g[0] / g[1]) == pytest.approx(0.5, rel=0.25)
    lam = l.lam
    l(st, gst, m, ids, z, ref)
    assert l.lam == lam


def test_ctc_windows_follow_the_peaks_in_order():
    lp = np.full((20, 4), -8.0)
    lp[:, 0] = -0.01
    lp[4], lp[14] = [-8, -8, -0.01, -8], [-8, -0.01, -8, -8]
    w = ctc_windows(lp, [2, 1], 80)
    assert w[0][0] < 18 < w[0][1] <= w[1][0] < 58 < w[1][1] <= 80
    assert ctc_windows(np.zeros((2, 4)), [1, 2, 3, 1, 2], 8) is None


def test_identity_rank_removes_the_rendition_from_its_own_mean():
    g = torch.Generator().manual_seed(0)
    centre = torch.randn(4, 1, 48, generator=g)
    lab = torch.arange(4).repeat_interleave(6)
    seg = centre[lab] + 0.05 * torch.randn(24, STEPS, 48, generator=g)
    seg[0] = centre[2] + 0.05 * torch.randn(STEPS, 48, generator=g)  # mislabelled: gloss 0, looks like gloss 2
    count = torch.tensor([6, 6, 6, 6])
    mean = torch.stack([seg[lab == k].mean(0) for k in range(4)])
    r = identity_rank(seg, lab, mean, count, torch.ones(6))
    assert r[0] > 0 and int(r[1:].sum()) == 0
    # A gloss seen once cannot be ranked and must not compete with the others.
    count1 = torch.tensor([1, 6, 6, 6])
    r = identity_rank(torch.cat((seg[:1], seg[6:])), torch.cat((lab[:1], lab[6:])), mean, count1, torch.ones(6))
    assert int(r.sum()) == 0


def test_clean_bank_drops_a_mislabelled_rendition_and_set_keeps_it():
    base = [clip(100 + k) for k in range(3)]
    noise = lambda i: 0.002 * torch.randn(base[0].shape, generator=torch.Generator().manual_seed(i))
    clips = [base[i % 3] + noise(i) for i in range(45)]
    lab = [i % 3 for i in range(45)]
    lab[0] = 1  # clip 0 shows sign 0 but is labelled 1
    cache = dict(state3d=clips, names=[str(i) for i in range(45)])
    win = dict(windows=[[("ABC"[k], 0.0, 1.0)] for k in lab], names=cache["names"], gloss=[["ABC"[k]] for k in lab], signer=["s"] * 45)
    x = sign_features(unpack_chereme_state(clips[0][None]))
    odd = resample(x, torch.tensor([0]), torch.tensor([0]), torch.tensor([len(clips[0])]))[0]
    near = {}
    for arm in ("set", "clean"):
        l = SignLoss(arm, cache, win, torch.device("cpu"), k=16)
        near[arm] = float((l.bank[l.ix["B"]] - odd).abs().amax((1, 2)).min())
    assert near["set"] < 1e-5 < near["clean"]
    assert l.log["clean_share"] == pytest.approx(44 / 45)


def test_set_distance_matches_group_distance():
    g = torch.Generator().manual_seed(0)
    x, e = torch.randn(5, STEPS, 48, generator=g), torch.randn(3, 4, STEPS, 48, generator=g)
    ok, var = torch.rand(3, 4, 6, generator=g) > 0.3, torch.rand(6, generator=g) + 0.5
    want = group_distance(x[:, None, None], e[None], ok[None], var).amin(-1)
    assert torch.allclose(set_distance(x, e, ok, var), want, atol=1e-4)


def test_relative_loss_gives_an_average_pose_no_credit():
    base = [clip(200 + k) for k in range(3)]
    noise = lambda i: 0.002 * torch.randn(base[0].shape, generator=torch.Generator().manual_seed(i))
    clips = [base[i % 3] + noise(i) for i in range(45)]
    cache = dict(state3d=clips, names=[str(i) for i in range(45)])
    win = dict(windows=[[("ABC"[i % 3], 0.0, 1.0)] for i in range(45)], names=cache["names"], gloss=[["ABC"[i % 3]] for i in range(45)], signer=["s"] * 45)
    gst, m = batch(cache, [0])
    average = unpack_chereme_state(torch.stack(base).mean(0)[None])
    l = {arm: SignLoss(arm, cache, win, torch.device("cpu"), k=8) for arm in ("clean", "rel", "cleanrel")}
    for q in l.values():
        q.rng = type("R", (), {"integers": lambda *_: 0})()
    right, middle, wrong = (float(l["rel"].raw(s, gst, m, [0])) for s in (gst, average, unpack_chereme_state(clips[1][None])))
    assert right < middle < wrong
    both = float(l["cleanrel"].raw(average, gst, m, [0]))
    assert both == pytest.approx(middle + float(l["clean"].raw(average, gst, m, [0])), rel=1e-5)


def test_sign_model_charges_for_breaking_a_stable_combination():
    """Two coordinates vary a lot between renditions but always together: only breaking the pair is an error."""
    g = torch.Generator().manual_seed(0)
    lab = torch.arange(4).repeat_interleave(60)
    base = torch.randn(4, 1, 48, generator=g)
    free = 2 * torch.randn(240, 1, 1, generator=g)
    seg = (base[lab] + 0.1 * torch.randn(240, 1, 48, generator=g)).repeat(1, STEPS, 1)
    seg[:, :, :2] += free
    m = SignModel(seg, lab, torch.bincount(lab), temperature=1.0)
    x = base[0].repeat(STEPS, 1)
    together, apart = x.clone(), x.clone()
    together[:, :2] += 1.0
    apart[:, 0] += 1.0
    apart[:, 1] -= 1.0
    z = m.logits(torch.stack((x, together, apart)))[:, 0]
    assert z[0] - z[1] < 0.2 * (z[0] - z[2])
    assert float((m.logits(seg).argmax(1) == lab).float().mean()) == 1.0


def test_sign_model_gives_an_average_pose_no_credit():
    """Two opposite signs: each is recognised, the pose halfway between them is recognised as neither."""
    g = torch.Generator().manual_seed(1)
    lab = torch.arange(2).repeat_interleave(600)
    v = 0.15 * torch.randn(1, 1, 48, generator=g).expand(1, STEPS, 48)
    base = torch.cat((v, -v))
    count = torch.tensor([600, 600, 2])  # the last sign is too rare to be modelled
    m = SignModel(base[lab] + torch.randn(1200, STEPS, 48, generator=g), lab, count)
    assert m.place.tolist() == [0, 1, -1]
    p = m.logits(torch.cat((base, 0 * v))).softmax(1)
    assert float(p[:2].diagonal().min()) > 0.9
    assert 0.2 < float(p[2, 0]) < 0.8


def test_balance_zero_counts_every_use_the_same(data):
    cache, win = data  # A is used 16 times, B and C 8 times
    a, b, c = SignLoss("clean", cache, win, torch.device("cpu"), k=4).weight
    assert b == c and a == pytest.approx(b / 2**0.5)
    assert SignLoss("clean", cache, win, torch.device("cpu"), k=4, balance=0).weight.tolist() == [1, 1, 1]
