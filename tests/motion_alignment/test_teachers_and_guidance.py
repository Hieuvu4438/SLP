"""Tests for MaDiS/Uni-Sign/MotionBERT teacher adapters, sharded cache, and guidance losses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from methods.motion_alignment.data.pose import make_length_mask
from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.teachers import (
    AdaptiveGuideWeight,
    MaDiSTeacher,
    PartGuidanceLoss,
    ShardedTeacherCache,
    SigntokTextAlignmentLoss,
    TeacherBundle,
    TeacherFeatureStats,
    UniSignTeacher,
    build_derangement,
    guide_lambda_schedule,
    sample_temporal_pairs,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import smplx_dir


def _has_real_assets() -> bool:
    return (
        Path("third_party/MaDiS/hf_assets/tokenizer.ckpt").is_file()
        and Path("third_party/unisign_ckpt/csl_stage1_weight.pth").is_file()
        and (
            (smplx_dir() / "smplx" / "SMPLX_NEUTRAL.npz").is_file()
            or (smplx_dir() / "smplx" / "SMPLX_NEUTRAL.pkl").is_file()
        )
    )


@pytest.mark.skipif(not _has_real_assets(), reason="Real MaDiS/Uni-Sign/SMPL-X assets not present")
def test_real_madis_and_unisign_strict_load_and_extraction():
    madis = MaDiSTeacher("third_party/MaDiS/hf_assets/tokenizer.ckpt", tap="s2")
    unisign = UniSignTeacher("third_party/unisign_ckpt/csl_stage1_weight.pth", pool=2)
    fk = DifferentiableSMPLXFK()

    # Teachers must be frozen with zero trainable parameters
    assert all(not p.requires_grad for p in madis.parameters())
    assert all(not p.requires_grad for p in unisign.parameters())

    cfg = yaml.safe_load(Path("configs/data/phoenix_smplx.yaml").read_text())
    sp = load_sign_smplx_split(cfg, "train")
    clip = torch.from_numpy(sp.targets[0][:40].copy())  # [40, 133]

    # Default bundle (A4: MaDiS body/hands + Uni-Sign coord)
    bundle = TeacherBundle(madis=madis, unisign=unisign, fk=fk)
    feats, valid = bundle.extract_clip(clip)
    assert valid is True
    assert feats["body"].shape == (20, 512)
    assert feats["lhand"].shape == (20, 512)
    assert feats["rhand"].shape == (20, 512)
    assert feats["coord"].shape == (20, 768)
    assert all(torch.isfinite(v).all() for v in feats.values())

    # Swapped teacher control (04_codec.md §5): hands <- Uni-Sign 256D, coord <- MaDiS 1536D
    swapped = TeacherBundle(madis=madis, unisign=unisign, fk=fk, control="swapped")
    s_feats, s_valid = swapped.extract_clip(clip)
    assert s_valid is True
    assert s_feats["lhand"].shape == (20, 256)
    assert s_feats["rhand"].shape == (20, 256)
    assert s_feats["coord"].shape == (20, 1536)

    # Degenerate zero-scale input to Uni-Sign -> valid=False, finite zeros
    zero_j = torch.zeros(16, 144, 3)
    zero_h = torch.zeros(16, 21, 3)
    u_zero, u_valid = unisign.extract_clip_from_fk(zero_j, zero_h, zero_h)
    assert u_valid is False
    assert u_zero["coord"].shape == (8, 768)
    assert torch.isfinite(u_zero["coord"]).all()


def test_random_teachers_frozen_and_deterministic():
    m1 = MaDiSTeacher(None, random_init=True, random_seed=17)
    m2 = MaDiSTeacher(None, random_init=True, random_seed=17)
    x = torch.randn(16, 133)
    f1 = m1.extract_clip(x)
    f2 = m2.extract_clip(x)
    for k in ("body", "lhand", "rhand"):
        assert torch.allclose(f1[k], f2[k])
    assert all(not p.requires_grad for p in m1.parameters())

    u1 = UniSignTeacher(None, random_init=True, random_seed=17)
    assert all(not p.requires_grad for p in u1.parameters())


def test_teacher_stats_and_sharded_cache_roundtrip(tmp_path):
    entries = []
    torch.manual_seed(1)
    for i in range(5):
        body = torch.randn(10 + 2 * i, 16)
        body[:, 0] = 5.0  # constant channel -> must be marked inactive!
        coord = torch.randn(10 + 2 * i, 24)
        entries.append((("phoenix", "train", f"c{i}"), {"body": body, "coord": coord}, i != 4))

    cache = ShardedTeacherCache(tmp_path / "tcache", shard_size=2)
    stats = cache.write_all(entries, std_floor=1e-4)
    assert stats.active_mask["body"][0].item() is False
    assert stats.active_mask["body"][1:].all().item() is True
    assert stats.std["body"][0].item() == pytest.approx(1e-4)

    cache2 = ShardedTeacherCache(tmp_path / "tcache", shard_size=2)
    cache2.load()
    assert len(cache2) == 5
    got = cache2.get(("phoenix", "train", "c0"))
    assert got is not None and got["valid"] is True
    assert torch.allclose(got["features"]["body"], entries[0][1]["body"], atol=1e-2)
    got_invalid = cache2.get(("phoenix", "train", "c4"))
    assert got_invalid is not None and got_invalid["valid"] is False


def test_derangement_and_temporal_pair_sampling():
    rng = np.random.default_rng(0)
    for n in (2, 3, 10, 50):
        perm = build_derangement(n, rng)
        assert sorted(perm.tolist()) == list(range(n))
        assert not np.any(perm == np.arange(n))

    near, far = sample_temporal_pairs(30, max_pairs=64)
    assert near is not None and far is not None
    assert len(near[0]) == 32 and len(far[0]) == 32
    assert ((near[1] - near[0]) >= 1).all() and ((near[1] - near[0]) <= 4).all()
    assert ((far[1] - far[0]) >= 5).all()

    # Short clip with no far pairs (>=5) returns far=None cleanly
    near_s, far_s = sample_temporal_pairs(4, max_pairs=64)
    assert near_s is not None and far_s is None


def test_part_guidance_loss_reweighting_and_adaptive_weight():
    # Test weight renormalization when only coord is active (A6)
    g_a6 = PartGuidanceLoss(
        z_dims={"body": 24, "lhand": 24, "rhand": 24, "coord": 24},
        teacher_dims={"coord": 32},
        active_groups=(False, False, False, True),
    )
    assert g_a6.weights["coord"] == pytest.approx(1.0)
    assert g_a6.weights["body"] == 0.0

    # Full 4-group guidance (A4)
    z_dims = {"body": 24, "lhand": 24, "rhand": 24, "coord": 24}
    t_dims = {"body": 32, "lhand": 32, "rhand": 32, "coord": 48}
    guide = PartGuidanceLoss(z_dims=z_dims, teacher_dims=t_dims, pairs_per_clip=32)

    torch.manual_seed(9)
    z_full = torch.randn(2, 16, 96, requires_grad=True)
    z_parts = {
        "body": z_full[..., 0:24],
        "lhand": z_full[..., 24:48],
        "rhand": z_full[..., 48:72],
        "coord": z_full[..., 72:96],
    }
    t_feats = {k: torch.randn(2, 16, d) for k, d in t_dims.items()}
    # Make a constant channel in stats to verify exclusion
    stats = TeacherFeatureStats(std_floor=1e-4)
    for k, v in t_feats.items():
        v_copy = v.clone()
        v_copy[:, :, 0] = 3.0
        t_feats[k] = v_copy
        stats.update(k, v_copy.reshape(-1, v_copy.shape[-1]))
    stats.finalize()

    mask = make_length_mask(torch.tensor([10, 16]), max_len=16)
    out = guide(z_parts, t_feats, mask, teacher_stats=stats)
    assert torch.isfinite(out["loss"]) and out["loss"].item() > 0.0

    # Adaptive gradient-norm balancing
    l_rec = (z_full * mask.unsqueeze(-1)).square().mean()
    adapt = AdaptiveGuideWeight(enabled=True, interval=20, clip_min=0.1, clip_max=10.0, ema=0.9)
    assert adapt.should_measure(2000) is True
    w = adapt.measure_and_update(
        l_rec,
        out["loss"],
        z_full,
        z_slices={"body": slice(0, 24), "lhand": slice(24, 48), "rhand": slice(48, 72), "coord": slice(72, 96)},
    )
    assert 0.1 <= w <= 10.0
    assert len(adapt.last_group_cosines) == 4
    assert adapt.should_measure(2001) is False
    assert adapt.should_measure(2020) is True
    assert adapt._initialized is True

    # Regression check: PartedMotionCodec.encode() -> z_parts MUST connect through enc.mu
    # so AdaptiveGuideWeight measures real gradients for BOTH L_rec and L_guide!
    from methods.motion_alignment.models import PartedMotionCodec

    codec = PartedMotionCodec(
        stride=2, z_dims=(8, 8, 8, 8), enc_width=32, enc_heads=4,
        dec_width=32, dec_heads=4, dec_blocks=2, dec_head_width=32, dropout=0.0,
    )
    guide_c = PartGuidanceLoss(
        z_dims=codec.z_dims_dict,
        teacher_dims={"body": 16, "lhand": 16, "rhand": 16, "coord": 24},
        pairs_per_clip=16,
    )
    x_pose = torch.randn(2, 16, 133)
    f_mask = make_length_mask(torch.tensor([12, 16]), max_len=16)
    c_out = codec(x_pose, f_mask)
    l_rec_c = (c_out.recon - x_pose).square().mean()
    tf_c = {k: torch.randn(2, 8, d) for k, d in [("body", 16), ("lhand", 16), ("rhand", 16), ("coord", 24)]}
    g_out_c = guide_c(c_out.enc.z_parts, tf_c, c_out.enc.token_mask)
    adapt_c = AdaptiveGuideWeight(enabled=True, interval=20, clip_min=0.1, clip_max=10.0, ema=0.9)
    w_c = adapt_c.measure_and_update(l_rec_c, g_out_c["loss"], c_out.enc.mu, z_slices=codec.z_slices)
    assert adapt_c._initialized is True, "AdaptiveGuideWeight must receive live gradients on enc.mu!"
    assert 0.1 <= w_c <= 10.0
    assert any(abs(v) > 0.0 for v in adapt_c.last_group_cosines.values())

    # Lambda ramp schedule
    assert guide_lambda_schedule(0) == 0.0
    assert guide_lambda_schedule(1999) == 0.0
    assert guide_lambda_schedule(4000) == pytest.approx(0.05)
    assert guide_lambda_schedule(6000) == pytest.approx(0.1)
    assert guide_lambda_schedule(9000) == pytest.approx(0.1)


def test_signtok_text_alignment_loss_with_duplicates_and_empty_content():
    loss_fn = SigntokTextAlignmentLoss(
        latent_dim=96, text_dim=64, codec_stride=2, window_frames=8, window_stride=4
    )
    torch.manual_seed(11)
    z = torch.randn(4, 16, 96, requires_grad=True)
    tok_mask = make_length_mask(torch.tensor([12, 16, 10, 14]), max_len=16)
    t_hid = torch.randn(4, 8, 64)
    t_inp = torch.randn(4, 8, 64)
    t_mask = make_length_mask(torch.tensor([5, 8, 4, 6]), max_len=8)
    c_mask = t_mask.clone()
    c_mask[2, :] = False  # row with zero content pieces must be skipped cleanly!

    texts = ["hello world", "hello   world", "goodbye", "bonjour"]
    lang_ids = torch.tensor([2, 2, 2, 0])
    out = loss_fn(z, tok_mask, t_hid, t_inp, t_mask, c_mask, texts, lang_ids)
    assert torch.isfinite(out["loss"]) and out["loss"].item() > 0.0
    out["loss"].backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    # Batch where all sentences are identical -> InfoNCE skipped cleanly, no NaN
    out_same = loss_fn(
        z.detach(), tok_mask, t_hid, t_inp, t_mask, c_mask,
        ["same", "same", "same", "same"], torch.tensor([2, 2, 2, 2]),
    )
    assert torch.isfinite(out_same["loss"])
    assert out_same["l_text_sent_nce"].item() == 0.0
