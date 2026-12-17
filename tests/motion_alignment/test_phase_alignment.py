"""Controls for the optional phase-conditioned motion alignment experiments."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from methods.motion_alignment.method import Method
from methods.motion_alignment.models.flow import (
    LatentFlowDiT,
    REPAHeads,
    compute_flow_step,
    trajectory_error,
)
from methods.motion_alignment.models.planner import PhasePlanner, combine_trajectories, smooth
from methods.motion_alignment.teachers.adapters import ShardedTeacherCache, TeacherBundle
from methods.motion_alignment.teachers.thmr import THMRTeacher, thmr_input
from methods.motion_alignment.training import apply_experiment_preset
from slp.config import compose


def test_planner_mask_and_smoothing_edges():
    torch.manual_seed(4)
    net = PhasePlanner(12, 8, width=24, heads=4).eval()
    text = torch.randn(1, 5, 12)
    tm = torch.ones(1, 5, dtype=torch.bool)
    lang = torch.tensor([1])
    m = torch.ones(1, 7, dtype=torch.bool)
    a = net(text, tm, lang, m)
    b = net(F.pad(text, (0, 0, 0, 4), value=1000), F.pad(tm, (0, 4)), lang, F.pad(m, (0, 6)))
    torch.testing.assert_close(a, b[:, :7])
    assert not b[:, 7:].any()
    torch.testing.assert_close(
        smooth(torch.ones_like(b), F.pad(m, (0, 6)), 10)[:, :7], torch.ones_like(a)
    )
    torch.testing.assert_close(combine_trajectories(a, 2 * a, m, strength=0, radius=4), a)
    torch.testing.assert_close(combine_trajectories(a, 2 * a, m, strength=1, radius=0), 2 * a)
    with pytest.raises(ValueError):
        smooth(a, m, -1)


def test_phase_changes_queries_and_ignores_padding():
    torch.manual_seed(17)
    for use_phase in [False, True]:
        net = LatentFlowDiT(8, 12, width=24, heads=4, blocks=2, phase_conditioning=use_phase).eval()
        m = torch.ones(1, 7, dtype=torch.bool)
        x = torch.zeros(1, 7, 8)
        cond = [
            torch.rand(1),
            torch.randn(1, 5, 12),
            torch.ones(1, 5, dtype=torch.bool),
            torch.tensor([1]),
        ]
        h = net.forward_prefix(x, *cond, m, depth=1)
        _, h_full = net(x, *cond, m, return_hidden_layer=1)
        torch.testing.assert_close(h, h_full)
        assert (h.std(dim=1).mean() > 1e-4).item() == use_phase
        hp = net.forward_prefix(F.pad(x, (0, 0, 0, 5), value=10), *cond, F.pad(m, (0, 5)), depth=1)
        torch.testing.assert_close(h, hp[:, :7])
        assert not hp[:, 7:].any()


def test_temporal_alignment_and_trajectory_objective():
    torch.manual_seed(8)
    m = torch.arange(13)[None] < torch.tensor([[13], [7]])
    text = torch.randn(2, 3, 12)
    tm = torch.ones(2, 3, dtype=torch.bool)
    lang = torch.zeros(2, dtype=torch.long)
    motion = torch.randn(2, 13, 8)
    t = torch.tensor([0.3, 0.65])
    heads = REPAHeads(24, {"coord": 6}, temporal=True)
    f = torch.randn(2, 13, 6)
    net = LatentFlowDiT(8, 12, width=24, heads=4, blocks=2, phase_conditioning=True)
    h = net.forward_prefix(motion, t, text, tm, lang, m, depth=1)
    a = heads(h, {"coord": f}, m, t)["l_repa"]
    f[~m] = 100
    b = heads(h.masked_fill(~m[..., None], 999), {"coord": f}, m, t)["l_repa"]
    torch.testing.assert_close(a, b)
    assert trajectory_error(motion, motion, m) == 0
    torch.testing.assert_close(trajectory_error(motion + 1, motion, m), torch.tensor(1.0))
    o = compute_flow_step(
        net,
        motion,
        m,
        text,
        tm,
        lang,
        teacher_feats={"coord": f},
        repa_heads=heads,
        repa_layer=1,
        repa_weight=0.05,
        trajectory_weight=0.35,
        t=t,
        text_drop_prob=0,
    )
    torch.testing.assert_close(o["loss"], o["l_fm"] + 0.05 * o["l_repa"] + 0.35 * o["l_trajectory"])
    o["loss"].backward()
    assert net.phase_proj.weight.grad.norm() > 0
    assert heads.heads["coord"].weight.grad.norm() > 0


def test_thmr_rotation_sign_hand_offset_and_missing_channels():
    x = torch.zeros(3, 133)
    x[:, 2] = torch.pi / 2
    offset = torch.zeros(90)
    offset[2] = torch.pi / 2
    v = thmr_input(x, offset, torch.zeros(274), torch.ones(274))
    assert v.shape == (3, 274)
    assert (v[:, :18] == 0).all() and (v[:, 258:] == 0).all()
    expected = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    torch.testing.assert_close(v[0, 18:24], expected)
    torch.testing.assert_close(v[0, 78:84], expected)


@pytest.mark.skipif(
    not Path("data/pretrained/thmr/last.ckpt").is_file(), reason="optional HandMDM assets"
)
def test_thmr_teacher_bundle_and_sliding_windows():
    net = THMRTeacher("data/pretrained/thmr")

    class FK(torch.nn.Module):
        mean = torch.zeros(133)
        std = torch.ones(133)
        left_hand_mean = right_hand_mean = torch.zeros(45)

    bundle = TeacherBundle(
        thmr=net, fk=FK(), body_target=None, hand_target=None, coordination_target="thmr"
    )
    x = torch.randn(20, 133)
    f, ok = bundle.extract_clip(x)
    assert ok and f["coord"].shape == (10, 256) and torch.isfinite(f["coord"]).all()
    assert bundle.target_dims == {"coord": 256}
    assert not any(p.requires_grad for p in net.parameters())
    assert torch.equal(net.extract_clip(x, FK()), f["coord"])


def test_cache_rejects_wrong_control_or_teacher(tmp_path):
    cache = ShardedTeacherCache(tmp_path)
    cfg = compose("motion_alignment", "phoenix_smplx")["method"]["teachers"]
    cache.metadata = {
        "split": "train",
        "control": "none",
        "body_target": "madis",
        "hand_target": "madis",
        "coordination_target": "unisign",
    }
    cache.validate_training_config(cfg)
    with pytest.raises(ValueError, match="coordination_target"):
        cache.validate_training_config({**cfg, "coordination_target": "thmr"})
    with pytest.raises(ValueError, match="control"):
        cache.validate_training_config({**cfg, "control": "random"})


def test_planner_roundtrip_without_sidecar(tmp_path):
    cfg = apply_experiment_preset(
        compose("motion_alignment", "phoenix_smplx"), "V2_phase", budget="smoke"
    )
    hp = cfg["method"]
    hp.update(device="cpu", precision="fp32")
    hp["text"].update(backend="bytes", byte_dim=12)
    hp["flow"].update(width=24, heads=4, blocks=2)
    hp["codec"]["encoder"].update(width=24, heads=4)
    hp["codec"]["decoder"].update(width=24, heads=4, blocks=1, head_width=24)
    from methods.motion_alignment.models import LatentStandardizer, build_codec

    ctx = SimpleNamespace(seed=0, ckpt_dir=tmp_path)
    m = Method(cfg, ctx)
    m.text_encoder = m._build_text_encoder()
    m.codec = build_codec(hp["codec"]).eval()
    m.duration_head = m._build_duration_head(12).eval()
    m.ema_flow = m._build_flow(96, 12).eval()
    m.standardizer = LatentStandardizer(dim=96)
    m.standardizer.metadata = {"encoder_sha256": "a"}
    m.ready = True
    pl = PhasePlanner(12, 96)
    aux = tmp_path / "planner.pt"
    torch.save(dict(planner=pl.state_dict(), stats={"encoder_sha256": "b"}), aux)
    with pytest.raises(ValueError, match="codec"):
        m.attach_planner(aux)
    torch.save(dict(planner=pl.state_dict(), stats=m.standardizer.metadata), aux)
    m.attach_planner(aux)
    m.save()
    aux.unlink()
    fresh = Method(cfg, ctx)
    fresh.load(tmp_path)
    inputs = [{"name": "id", "src": "phoenix", "text": "Probe"}]
    torch.testing.assert_close(m.predict(inputs)[0], fresh.predict(inputs)[0])


def test_window_nce_content_mask_duplicates_and_negatives():
    from methods.motion_alignment.teachers import SigntokTextAlignmentLoss

    mod = SigntokTextAlignmentLoss(4, 4, contrastive_words=True)
    with torch.no_grad():
        mod.word_proj.weight.copy_(torch.eye(4))
    z = torch.eye(4)[:, None, :].expand(-1, 6, -1).clone().requires_grad_()
    m = torch.arange(6)[None, :] < torch.tensor([[3], [5], [6], [6]])
    words = z.detach().clone()
    valid = m.clone()
    valid[3] = False
    texts = ["A", "B", "C", "D"]
    lang = torch.zeros(4, dtype=torch.long)

    def loss(feats, sentences):
        return mod._window_nce(z, m, feats, valid, sentences, lang)

    base = loss(words, texts)
    assert loss(words[[1, 0, 2, 3]], texts) > base
    assert loss(words, ["A", "A", "A", "D"]) == 0
    assert loss(words, ["A", "A", "C", "D"]) > base
    words[~valid] = 1000
    torch.testing.assert_close(base, loss(words, texts))
    base.backward()
    assert torch.isfinite(z.grad).all()
    assert torch.count_nonzero(z.grad[~m]) == 0


def test_selection_restores_raw_ema_heads_and_weights_tail_by_clip(tmp_path, monkeypatch):
    import numpy as np

    from methods.motion_alignment.data import FrozenTextEncoder, MotionClipDataset
    from methods.motion_alignment.models import DirectIdentityCodec, LatentStandardizer
    from methods.motion_alignment.training import stages
    from slp.data.base import Split

    cfg = apply_experiment_preset(
        compose("motion_alignment", "phoenix_smplx"), "V2_repa", budget="smoke"
    )["method"]
    cfg["flow"]["train"].update(patience=1, eval_every=1, updates=5, batch=2, microbatch=2)
    cfg["flow"]["repa"]["layer"] = 1

    class Cache:
        def get(self, key):
            return {"features": {"coord": torch.ones(4, 6)}, "valid": True}

    split = Split(
        [{"name": str(i), "lang": "de_DGS", "src": "phoenix", "text": "X"} for i in range(3)],
        [np.ones((4, 133), dtype=np.float32) for _ in range(3)],
        meta={"split": "train"},
    )
    ds = MotionClipDataset([split], teacher_cache=Cache())
    flow = LatentFlowDiT(133, 12, width=24, heads=4, blocks=2, phase_conditioning=True)
    text = FrozenTextEncoder(backend="bytes", byte_dim=12)
    heads = REPAHeads(24, {"coord": 6})
    real = stages.compute_flow_step
    values = iter([1.0, 4.0, 3.0, 3.0])

    def fake_val(net, *args, **kwargs):
        if net.training:
            return real(net, *args, **kwargs)
        return {"l_fm": torch.tensor(next(values))}

    monkeypatch.setattr(stages, "compute_flow_step", fake_val)
    result = stages.train_flow(
        flow,
        DirectIdentityCodec(),
        LatentStandardizer(dim=133),
        text,
        ds,
        ds,
        cfg,
        device=torch.device("cpu"),
        ckpt_dir=tmp_path,
        repa_heads=heads,
    )
    assert result["best_val_fm"] == 2 and result["best_step"] == 1
    ck = torch.load(tmp_path / "flow_best.pt", weights_only=True)
    assert result["ema"].updates == 1
    for module, expected in [
        (flow, ck["flow"]),
        (heads, ck["repa_heads"]),
        (result["ema"].module, ck["ema"]["module"]),
    ]:
        for key, value in module.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
