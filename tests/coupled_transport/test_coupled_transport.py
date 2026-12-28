"""Unit tests for methods/coupled_transport: 6D codec, confidence gating, coupled 4-part transport, palm loss, E2E fit/save/load."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from slp import geometry as G
from slp.data import Split

from methods.coupled_transport import method as M
from methods.coupled_transport.hands import confidence, gate_weight
from methods.coupled_transport.layers import slower
from methods.coupled_transport.losses import JOINT, render_losses
from methods.coupled_transport.renderer import ARM, LEFT, POSE, POSE_6D, RIGHT, PoseCodec, Renderer, to_soke_pack
from methods.coupled_transport.transport import PARTS, CoupledTransport, carry, smooth_noise


def fake_kinematics(x):
    """Differentiable stand-in returning (body [...,12,3], hands [...,2,21,3], wrist_r [...,2,3,3])."""
    lead, gen = x.shape[:-1], torch.Generator().manual_seed(0)
    trunk = x[..., [0, 1, 2, 9, 10, 11]] @ torch.randn(6, 36, generator=gen).to(x)
    body = trunk.view(*lead, 12, 3).clone()
    a, b, c = (torch.randn(*k, generator=gen).to(x) for k in ((12, 9), (45, 63), (12, 63)))
    for s in (0, 1):
        body[..., JOINT[s], :] = (x[..., ARM[s]] @ a).view(*lead, 3, 3)
    hands = [x[..., u] @ b + x[..., ARM[s]] @ c for s, u in enumerate((LEFT, RIGHT))]
    w_aa = torch.stack((x[..., 24:27], x[..., 27:30]), -2)
    wrists = G.aa_to_matrix(0.2 * w_aa)
    return 0.05 * body, 0.05 * torch.stack(hands, -2).view(*lead, 2, 21, 3), wrists


def test_6d_codec_roundtrip_and_zero_init_identity():
    torch.manual_seed(0)
    mean = torch.randn(POSE) * 0.1
    std = torch.ones(POSE) * 0.5
    hand_mean = torch.randn(41, 3) * 0.1
    codec = PoseCodec(mean, std, hand_mean)
    # Zero delta maps to zero normalized SOKE feature
    z0 = torch.zeros(2, 5, POSE_6D)
    s0 = codec.to_soke(z0)
    assert torch.allclose(s0, torch.zeros(2, 5, POSE), atol=1e-4)
    # Arbitrary moderate poses roundtrip accurately
    x = torch.randn(2, 8, POSE) * 0.4
    y6 = codec.from_soke_to_6d(x)
    x_rec = codec.to_soke(y6)
    assert torch.allclose(x, x_rec, atol=1e-4)


def test_entropy_gate_monotonic_and_masked():
    sharp = torch.zeros(1, 2, 2, 64)
    sharp[..., 3] = 1.0
    flat = torch.full((1, 2, 2, 64), 1.0 / 64)
    assert float(confidence(sharp).min()) > 0.99
    assert float(confidence(flat).max()) < 1e-4
    seen = torch.tensor([[[True, False], [True, True]]])
    w_sharp = gate_weight(sharp, seen, "entropy", 0.7, 1.5, 0.85)
    w_flat = gate_weight(flat, seen, "entropy", 0.7, 1.5, 0.85)
    assert w_sharp[0, 0, 0] == pytest.approx(0.85, abs=1e-4)
    assert w_sharp[0, 0, 1] == 0.0  # unseen hand
    assert float(w_flat.max()) < 1e-3


def test_coupled_transport_cross_part_interaction_and_smooth_noise():
    assert sorted(sum(PARTS, [])) == list(range(POSE))
    torch.manual_seed(0)
    n_iid = smooth_noise((4, 80, 16), 0.0, "cpu")
    n_sm = smooth_noise((4, 80, 16), 2.5, "cpu")
    assert abs(float(n_sm.std()) - 1.0) < 0.12
    # Smooth noise has strongly positive lag-1 temporal autocorrelation
    corr = float((n_sm[:, :-1] * n_sm[:, 1:]).mean())
    assert corr > 0.75 and abs(float((n_iid[:, :-1] * n_iid[:, 1:]).mean())) < 0.15

    # Cross-part attention couples arms to fingers; decoupled keeps them independent
    coupled = CoupledTransport(32, 2, 4, 8, 0.0, coupled=True).eval()
    decoupled = CoupledTransport(32, 2, 4, 8, 0.0, coupled=False).eval()
    for net in (coupled, decoupled):
        for p in net.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std=0.05)
    x1 = torch.randn(1, 24, POSE)
    x2 = x1.clone()
    x2[..., 30:120] += 2.0  # perturb fingers only
    gone, mask, t = torch.zeros(1, 24, 2), torch.ones(1, 24, dtype=torch.bool), torch.tensor([0.5])
    assert not torch.allclose(coupled(x1, gone, mask, t)[..., :30], coupled(x2, gone, mask, t)[..., :30])
    assert torch.allclose(decoupled(x1, gone, mask, t)[..., :30], decoupled(x2, gone, mask, t)[..., :30], atol=1e-5)

    # A probability of being out of sight is told as seen / not seen, as in training
    soft = torch.full((1, 24, 2), 0.3)
    assert torch.equal(coupled(x1, soft, mask, t), coupled(x1, gone, mask, t))
    assert torch.equal(coupled(x1, 1 - soft, mask, t), coupled(x1, 1 - gone, mask, t))

    # Slow hold works identically on coupled transport
    base = 0.1 * torch.randn(2, 80, POSE).cumsum(1)
    held = carry(coupled, base, torch.zeros(2, 80, 2), torch.ones(2, 80, dtype=torch.bool), torch.zeros_like(base), 5, 0.7)
    free = carry(coupled, base, torch.zeros(2, 80, 2), torch.ones(2, 80, dtype=torch.bool), torch.zeros_like(base), 5, None)
    assert slower(held - base, torch.ones(2, 80, dtype=torch.bool), 0.7)[..., :30].abs().mean() < 0.2 * slower(free - base, torch.ones(2, 80, dtype=torch.bool), 0.7)[..., :30].abs().mean()


def test_factored_6d_renderer_and_palm_loss():
    torch.manual_seed(0)
    net = Renderer(5, 16, 2, 32, 2, 4, 0.0, 4, read=True, draws=False, rep="6d", factored_head=True)
    codec = PoseCodec(torch.zeros(POSE), torch.ones(POSE), torch.zeros(41, 3))
    g, item, n = torch.tensor([[0, 1, 2]]), torch.ones(1, 3, dtype=torch.bool), torch.tensor([24])
    mem, meaning = net.read(torch.randn(1, 5, 16), torch.ones(1, 5, dtype=torch.bool), n, torch.rand(1, 1, 5))
    who = torch.tensor([0])
    h, ld = net.encode(g, torch.ones(1, 3), torch.zeros(1, 3), item, who, meaning)
    from methods.coupled_transport.renderer import layout
    y, shp = net.split(net(h, *layout(0 * ld, item, n, 24), who, mem))
    assert y.shape == (1, 24, POSE_6D + 2 + 48) and shp.shape == (1, 24, 2, 4)
    pack = to_soke_pack(y, codec)
    assert pack.shape == (1, 24, POSE + 26)
    x = torch.randn(1, 24, POSE) * 0.2
    b, ha, wr = fake_kinematics(x)
    batch = dict(x=x, body=b, hands=ha, wrist_r=wr, ok=torch.ones(1, 24, 2, dtype=torch.bool), mask=torch.ones(1, 24, dtype=torch.bool), shape=torch.zeros(1, 24, 2, dtype=torch.long))
    L = render_losses(fake_kinematics, y, batch, torch.zeros(POSE), shp, codec=codec,
                      kinematics_rot=lambda R, e: fake_kinematics(torch.cat((G.matrix_to_aa(R).flatten(-2), e), -1)))
    assert all(torch.isfinite(v) for v in L.values()) and "palm" in L


class DummyWords:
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


HP = dict(
    device="cpu", language_model="", plans=".", trained=None, init_renderer=None, again=False, debug_limit=None,
    told=dict(evidence=True, signer=True),
    renderer=dict(repr="6d", factored_head=True, width=32, layers=1, heads=4, dropout=0.0, shapes=3, read=True, draw=False,
                  steps=3, passes=0, batch=2, lr=1e-3, warmup=1, average=0.5, predicted_plans=0.5, least=1,
                  hide_name=0.1, hide_signer=0.1, hide_word=0.1, hand_joint_weight=8.0,
                  weights=dict(pose=1.0, joint=1.0, choice=1.0, speed=1.0, state=0.1, shape=0.2, duration=0.2, palm=0.5)),
    transport=dict(folds=2, coupled=True, gt_leak=False, steady=0.24, start=0.25, noise_smooth=2.5, told=False,
                   width=32, heads=4, window=8, layers=1, steps=3, batch=2, lr=1e-3, warmup=1, second=0.25,
                   weights=dict(pose=1.0, joint=1.0, speed=1.0, palm=0.5)),
    decode=dict(clear=True, signer="mean", gate="entropy", shape=0.7, shape_scale=1.5, shape_max=0.85, shape_smooth=3,
                choose="law", cut=None, steps=3, hold=0.7, meet=None, guide=1.0, seed=0, batch=2),
)


@pytest.fixture
def env(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    names, texts = [f"c{k}-{k % 2}-rgb" for k in range(6)], ["a", "b", "c", "d", "a", "b"]
    plan = {n: [["A", 0.1, 0.5], ["B", 0.5, 0.9]] for n in names}
    (tmp_path / "plans.json").write_text(json.dumps(dict(train=plan, unseen=dict(a=["B", "A"]), val=[["A"], ["Z", "B"], []])))
    (tmp_path / "evidence.json").write_text(json.dumps({n: [3.0, -1.0] if k % 2 else [2.5, 4.0] for k, n in enumerate(names)}))
    (tmp_path / "sign_planner.json").write_text(json.dumps(dict(asks={})))
    monkeypatch.setattr(M, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(M, "Sentences", DummyWords)
    monkeypatch.setattr(M.Method, "_kinematics", lambda self, x: fake_kinematics(x.float()))
    monkeypatch.setattr(M.Method, "_kinematics_rot", lambda self, R, e: fake_kinematics(torch.cat((G.matrix_to_aa(R).flatten(-2), e), -1)))
    monkeypatch.setitem(M.LANGUAGE, "toy", "xx")
    train = Split([dict(name=n, text=t) for n, t in zip(names, texts)], [rng.normal(size=(k, POSE)).astype(np.float32) * 0.2 for k in (40, 48, 44, 36, 40, 52)])
    val = Split([dict(name=f"v{k}", text=t) for k, t in enumerate(["a", "c", "x"])], [None] * 3)

    def make(**kw):
        d = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
        (d / "checkpoints").mkdir(parents=True)
        m = object.__new__(M.Method)
        cfg = dict(data=dict(source="toy", root="."), method=HP | kw)
        m.cfg, m.hparams, m.ctx = cfg, cfg["method"], SimpleNamespace(seed=0, logger=SimpleNamespace(info=lambda s: None), log_metrics=lambda *a, **k: None, run_dir=d, ckpt_dir=d / "checkpoints")
        return m

    return make, train, val


def test_end_to_end_fit_predict_save_and_no_dup_on_decode(env):
    make, train, val = env
    m = make()
    torch.manual_seed(0)
    m.fit(train, val)
    out = m.predict(val.inputs)
    assert len(out) == 3 and all(np.isfinite(y).all() and y.shape[1] == POSE for y in out)
    m.save()
    assert (m.ctx.ckpt_dir / "model.pt").exists() and (m.ctx.ckpt_dir / "folds.pt").exists()

    # Decode-only run reproduces output exactly AND does not duplicate model.pt
    dec = make(trained=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)))
    dec.fit(train, val)
    for a, b in zip(out, dec.predict(val.inputs)):
        assert np.allclose(a, b, atol=1e-5)
    dec.save()
    assert not (dec.ctx.ckpt_dir / "model.pt").exists() and (dec.ctx.ckpt_dir / "checkpoint_ref.txt").exists()

    # init_renderer trains ONLY Stage-2 transport on a frozen renderer + folds without duplicating folds.pt
    st2 = make(init_renderer=str(m.ctx.run_dir.relative_to(M.PROJECT_ROOT)), again=True)
    st2.fit(train, val)
    assert len(st2.predict(val.inputs)) == 3
    st2.save()
    assert (st2.ctx.ckpt_dir / "model.pt").exists() and not (st2.ctx.ckpt_dir / "folds.pt").exists()

    # A renderer-only run can be continued: it learns the folds, works the prices out again on unseen clips and keeps both
    alone = make(transport=None)
    alone.fit(train, val)
    alone.save()
    assert not (alone.ctx.ckpt_dir / "folds.pt").exists()
    on = make(init_renderer=str(alone.ctx.run_dir.relative_to(M.PROJECT_ROOT)))
    on.fit(train, val)
    assert len(on.folds) == 2 and on.transport is not None and not torch.equal(on.law["price"], alone.law["price"])
    assert all(torch.equal(a, b) for a, b in zip(on.renderer.state_dict().values(), alone.renderer.state_dict().values()))
    on.save()
    assert (on.ctx.ckpt_dir / "folds.pt").exists()
