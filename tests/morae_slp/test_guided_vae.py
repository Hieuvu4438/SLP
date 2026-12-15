from __future__ import annotations

import json
import logging

import numpy as np
import pytest
import torch

from slp.config import compose
from slp.data import Split
from slp.registry import get_method
from slp.tracking.run import RunContext

from methods.morae_slp.alignment import (AlignmentHead, adaptive_weight, align_config,
                                         build_guide, vf_losses)
from methods.morae_slp.autoencoder import LatentSpace, autoencoder_losses
from methods.morae_slp.data import POSE_DIM
from methods.morae_slp.jepa import SignJEPA
from methods.morae_slp.stages import save_jepa

# Helpers copied from test_morae_slp.py (test modules are not a package).
TINY_ENCODER = {"width": 16, "depth": 2, "heads": 2, "mlp_ratio": 2.0, "input_velocity": True,
                "feature_layers": 2}
TINY_SPACE = {"latent_dim": 4, "encoder": TINY_ENCODER,
              "compressor": {"attn_width": 32, "heads": 4, "rope": True},
              "decoder": {"width": 16, "depth": 1, "heads": 2}}
AE_CFG = {"part_weights": [1, 2, 2, 1], "kl_weight": 1e-4, "velocity_weight": 0.5,
          "fk_weight": 0.0, "fk_frames": 4}


def _jepa():
    return SignJEPA(width=16, depth=2, heads=2, pred_width=8, pred_depth=1, pred_heads=2,
                    mlp_ratio=2.0, input_velocity=True, feature_layers=2)


def _tiny_cfg(*extra):
    return compose("morae_slp", "phoenix_smplx", [
        "method.device=cpu", "method.precision=fp32", "method.workers=0",
        "method.text.backend=bytes", "method.text.byte_dim=8", "method.latent.dim=4",
        "method.jepa.width=16", "method.jepa.depth=2", "method.jepa.heads=2",
        "method.jepa.pred_width=8", "method.jepa.pred_depth=1", "method.jepa.pred_heads=2",
        "method.jepa.feature_layers=2", "method.jepa.updates=2", "method.jepa.batch_size=3",
        "method.jepa.microbatch=2", "method.jepa.crop_min=2", "method.jepa.crop_max=6",
        "method.ae.compressor.attn_width=32", "method.ae.compressor.heads=4",
        "method.ae.decoder.width=16", "method.ae.decoder.depth=1", "method.ae.decoder.heads=2",
        "method.ae.updates=2", "method.ae.batch_size=3", "method.ae.microbatch=2",
        "method.ae.crop_min=2", "method.ae.crop_max=12", "method.ae.velocity_weight=0.5",
        "method.flow.width=16", "method.flow.depth=2", "method.flow.heads=2", "method.flow.ff=32",
        "method.flow.updates=2", "method.flow.batch_size=3", "method.flow.microbatch=2",
        "method.flow.snapshot_steps=[1]", "method.flow.max_frames=64",
        "method.sampler.steps=2", "method.sampler.min_frames=3", "method.sampler.max_frames=14",
        "method.sampler.batch_size=2", "method.sampler.cfg_scale=2.0", *extra,
    ])


def _toy_split():
    inputs = [{"name": "clip/one", "text": "heute Sonne", "lang": "de_DGS"},
              {"name": "clip/two", "text": "regen", "src": "phoenix"},
              {"name": "clip/three", "text": "morgen wind", "lang": "de_DGS"}]
    rng = np.random.default_rng(2026)
    targets = [rng.normal(size=(n, POSE_DIM)).astype(np.float32) for n in (5, 9, 12)]
    return inputs, Split(inputs, targets)


TINY_JEPA = {"width": 16, "depth": 2, "heads": 2, "mlp_ratio": 2.0, "input_velocity": True,
             "feature_layers": 2}


@pytest.fixture
def small_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _cfg(**align):
    return align_config({"latent": {"kind": "vae"},
                         "align": {"weight": 0.1, "target": "random", **align}})


# ----------------------------------------------------------------------------- loss definition
def test_vf_losses_vanish_for_the_guide_itself_and_ignore_padding():
    torch.manual_seed(0)
    f = torch.randn(2, 6, 8)
    valid = torch.tensor([[1] * 6, [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    zero = vf_losses(f, f, valid, 0.0, 0.0)
    assert all(float(x) < 1e-6 for x in zero)
    # Scaling a frame does not change cosines.
    scaled = f * torch.rand(2, 6, 1).add(0.5)
    assert all(float(x) < 1e-6 for x in vf_losses(scaled, f, valid, 0.0, 0.0))
    # Padded frames never contribute.
    noisy = f.clone()
    noisy[1, 3:] = torch.randn(3, 8) * 100
    p = torch.randn(2, 6, 8)
    p2 = p.clone()
    p2[1, 3:] = torch.randn(3, 8)
    for a, b in zip(vf_losses(p, f, valid, 0.5, 0.25), vf_losses(p2, noisy, valid, 0.5, 0.25)):
        torch.testing.assert_close(a, b)


def test_vf_losses_follow_the_va_vae_formulas():
    torch.manual_seed(1)
    p, f = torch.randn(1, 4, 5), torch.randn(1, 4, 5)
    valid = torch.ones(1, 4, dtype=torch.bool)
    m1, m2 = 0.5, 0.1
    pn, fn = torch.nn.functional.normalize(p, dim=-1), torch.nn.functional.normalize(f, dim=-1)
    cos = (pn * fn).sum(-1)
    expected_cos = torch.relu(1 - m1 - cos).mean()
    sp, sf = pn[0] @ pn[0].T, fn[0] @ fn[0].T
    expected_dist = torch.relu((sp - sf).abs() - m2).mean()
    l_cos, l_dist = vf_losses(p, f, valid, m1, m2)
    torch.testing.assert_close(l_cos, expected_cos)
    torch.testing.assert_close(l_dist, expected_dist)
    # Opposite directions: cosine term 1 - m1 + 1, distance term unchanged (sign-invariant).
    l_cos, l_dist2 = vf_losses(-f, f, valid, m1, m2)
    torch.testing.assert_close(l_cos, torch.tensor(2 - m1))
    assert float(l_dist2) == 0.0


def test_adaptive_weight_is_the_gradient_norm_ratio():
    w = torch.tensor([3.0, 4.0], requires_grad=True)
    rec = (w ** 2).sum()           # grad 2w -> norm 10
    align = 0.5 * w.sum()          # grad 0.5 -> norm sqrt(0.5)
    lam = adaptive_weight(rec, align, w, 1e8)
    torch.testing.assert_close(lam, torch.tensor(10.0 / (0.5 ** 0.5 + 1e-4)))
    assert not lam.requires_grad
    assert float(adaptive_weight(rec, align, w, 2.0)) == 2.0


def test_align_config_defaults_and_validation():
    assert align_config({"latent": {"kind": "vae"}}) is None
    assert align_config({"latent": {"kind": "vae"}, "align": {"weight": 0}}) is None
    cfg = _cfg()
    assert (cfg["cos_margin"], cfg["dist_margin"], cfg["adaptive"]) == (0.5, 0.25, True)
    with pytest.raises(ValueError, match="teacher"):
        align_config({"latent": {"kind": "vae"}, "align": {"weight": 0.1, "target": "jepa"}})
    with pytest.raises(ValueError, match="trains its encoder"):
        align_config({"latent": {"kind": "jepa"}, "align": {"weight": 0.1, "target": "random"}})
    with pytest.raises(ValueError, match="Unknown"):
        align_config({"latent": {"kind": "vae"}, "align": {"weight": 0.1, "typo": 1}})
    with pytest.raises(ValueError, match="target"):
        align_config({"latent": {"kind": "vae"}, "align": {"weight": 0.1, "target": "dino"}})


# ----------------------------------------------------------------------------- guides
def test_random_guide_is_seeded_frozen_and_leaves_the_global_rng_alone():
    cfg = _cfg(random_seed=5)
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    a, info = build_guide(cfg, TINY_JEPA, torch.device("cpu"))
    assert torch.equal(before, torch.random.get_rng_state())
    b, _ = build_guide(cfg, TINY_JEPA, torch.device("cpu"))
    c, _ = build_guide(_cfg(random_seed=6), TINY_JEPA, torch.device("cpu"))
    assert info == {"target": "random", "random_seed": 5, "width": 16, "feature_layers": 2}
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb) and not pa.requires_grad
    assert any(not torch.equal(pa, pc) for pa, pc in zip(a.parameters(), c.parameters()))
    a.train()
    assert not a.training and not a.encoder.training


def test_jepa_guide_matches_the_teacher_features(tmp_path):
    torch.manual_seed(0)
    jepa = _jepa()
    path = tmp_path / "jepa.pt"
    save_jepa(jepa, {**TINY_JEPA, "pred_width": 8, "pred_depth": 1, "pred_heads": 2}, path)
    cfg = align_config({"latent": {"kind": "vae"},
                        "align": {"weight": 0.1, "target": "jepa", "teacher": str(path)}})
    guide, info = build_guide(cfg, TINY_JEPA, torch.device("cpu"))
    assert info["target"] == "jepa"
    poses, lengths = torch.randn(2, 7, POSE_DIM), torch.tensor([7, 4])
    expected = jepa.features(poses, lengths)
    torch.testing.assert_close(guide(poses, lengths)[0], expected[0])
    torch.testing.assert_close(guide(poses, lengths)[1, :4], expected[1, :4])


# ----------------------------------------------------------------------------- codec loss
def test_guided_codec_loss_trains_projection_and_encoder_but_not_the_guide(small_cpu):
    torch.manual_seed(0)
    space = LatentSpace("vae", **TINY_SPACE).train()
    cfg = _cfg()
    guide, info = build_guide(cfg, TINY_JEPA, torch.device("cpu"))
    head = AlignmentHead(cfg, space.latent_dim, guide, info).train()
    poses, lengths = torch.randn(2, 9, POSE_DIM), torch.tensor([9, 5])
    plain = autoencoder_losses(space, poses, lengths, AE_CFG)
    torch.manual_seed(1)
    guided = autoencoder_losses(space, poses, lengths, AE_CFG, align=head)
    for key in ("align_cos", "align_dist", "align_lambda"):
        assert key in guided and torch.isfinite(guided[key])
    assert "align_cos" not in plain
    assert float(guided["align_lambda"]) > 0
    guided["loss"].backward()
    assert head.proj.weight.grad is not None and head.proj.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in space.encoder.parameters())
    assert all(p.grad is None for p in guide.parameters())


def test_guided_codec_evaluation_uses_the_unit_weight(small_cpu):
    torch.manual_seed(0)
    space = LatentSpace("vae", **TINY_SPACE).eval()
    cfg = _cfg()
    guide, info = build_guide(cfg, TINY_JEPA, torch.device("cpu"))
    head = AlignmentHead(cfg, space.latent_dim, guide, info).eval()
    with torch.no_grad():
        out = autoencoder_losses(space, torch.randn(1, 6, POSE_DIM), torch.tensor([6]), AE_CFG,
                                 align=head)
    assert float(out["align_lambda"]) == 1.0
    assert torch.isfinite(out["loss"])


def test_guided_vae_fits_with_the_method_and_saves_a_plain_codec(tmp_path, small_cpu):
    cfg = _tiny_cfg("method.latent.kind=vae", "method.align.weight=0.1",
                    "method.align.target=random", "method.sampler.solver=euler",
                    "method.sampler.cfg_scale=1.0", "method.flow.text_mode=adaln")
    inputs, split = _toy_split()
    model = get_method("morae_slp")(cfg, RunContext(tmp_path, 3, logging.getLogger(__name__)))
    model.fit(split, split)
    pred = model.predict(inputs[:2])
    assert all(np.isfinite(p).all() for p in pred)
    from methods.morae_slp.stages import load_space

    space, spec = load_space(tmp_path / "checkpoints" / "ae.pt", torch.device("cpu"))
    assert spec["kind"] == "vae"
    assert not any(k.startswith(("proj", "guide")) for k in space.state_dict())
    history = [json.loads(line) for line in
               (tmp_path / "metrics_history.jsonl").read_text().splitlines()]
    assert any("ae/train_align_cos" in row and "ae/val_align_dist" in row for row in history)


def test_align_with_a_jepa_codec_is_refused(tmp_path, small_cpu):
    cfg = _tiny_cfg("method.latent.kind=jepa", "method.align.weight=0.1",
                    "method.align.target=random")
    _, split = _toy_split()
    model = get_method("morae_slp")(cfg, RunContext(tmp_path, 3, logging.getLogger(__name__)))
    with pytest.raises(ValueError, match="trains its encoder"):
        model.fit(split, split)



def test_zero_margins_keep_a_gradient_where_the_paper_margins_vanish():
    torch.manual_seed(0)
    f = torch.randn(1, 8, 16) + 3.0          # features with a large shared component
    p = f + 0.5 * torch.randn(1, 8, 16)      # a projection that is close but not equal
    valid = torch.ones(1, 8, dtype=torch.bool)
    for margins, expect_active in (((0.5, 0.25), False), ((0.0, 0.0), True)):
        q = p.clone().requires_grad_(True)
        l_cos, l_dist = vf_losses(q, f, valid, *margins)
        (l_cos + l_dist).backward()
        assert (q.grad.abs().sum() > 0) == expect_active
