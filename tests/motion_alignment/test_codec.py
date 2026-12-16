"""Tests for neural layers, PartedMotionCodec, FlatMotionCodec, VAE, SSL, and padding independence."""

from __future__ import annotations

import pytest
import torch

from methods.motion_alignment.data.pose import POSE_DIM, make_length_mask
from methods.motion_alignment.models import (
    DirectIdentityCodec,
    FlatMotionCodec,
    PartedMotionCodec,
    SSLMaskedPredictor,
    build_codec,
    sample_ssl_pose_mask,
)
from methods.motion_alignment.models.codec import make_ema_codec_copy, update_ema_weights


@pytest.mark.parametrize(
    "stride,z_dims,expected_dec_in",
    [
        (1, (12, 12, 12, 12), 408),
        (1, (16, 16, 16, 16), 416),
        (2, (16, 16, 16, 16), 416),
        (2, (24, 24, 24, 24), 432),
        (2, (32, 32, 32, 32), 448),
        (4, (48, 48, 48, 48), 480),
        (2, (20, 28, 28, 20), 424),  # asymmetric 20/28/28/20 check
    ],
)
def test_codec_stride_dim_algebra_and_shapes(stride, z_dims, expected_dec_in):
    codec = PartedMotionCodec(
        stride=stride,
        z_dims=z_dims,
        enc_width=192,
        dec_width=384,
        dec_head_width=192,
        dropout=0.0,
    ).eval()
    assert codec.dec_up_body.in_features == expected_dec_in
    assert codec.dec_up_body.out_features == 192 * stride

    t_len = 120 if (stride == 2 and z_dims == (24, 24, 24, 24)) else 24
    x = torch.randn(3, t_len, POSE_DIM)
    mask = make_length_mask(torch.tensor([t_len // 3 // 4 * 4 or 8, t_len // 2 // 4 * 4 or 12, t_len]), max_len=t_len)
    with torch.no_grad():
        out = codec(x, mask)
    assert out.enc.z.shape == (3, t_len // stride, sum(z_dims))
    assert out.recon.shape == (3, t_len, POSE_DIM)
    assert torch.isfinite(out.recon).all()
    # Padded frames must be exact zero
    len0 = int(mask[0].sum().item())
    assert out.recon[0, len0:].abs().max().item() == 0.0
    assert out.enc.z[0, len0 // stride :].abs().max().item() == 0.0


def test_padding_independence_parted_and_flat():
    torch.manual_seed(42)
    x_short = torch.randn(1, 40, POSE_DIM)
    x_long = torch.randn(1, 80, POSE_DIM)
    m_short = make_length_mask(torch.tensor([40]), max_len=40)

    # Batch clip 0 (len 40, padded with garbage!) alongside clip 1 (len 80)
    x_batched = torch.zeros(2, 80, POSE_DIM)
    x_batched[0, :40] = x_short[0]
    x_batched[0, 40:] = 123.45  # garbage in padded tail
    x_batched[1] = x_long[0]
    m_batched = make_length_mask(torch.tensor([40, 80]), max_len=80)

    for codec in (
        PartedMotionCodec(stride=2, z_dims=(24, 24, 24, 24), enc_width=64, enc_heads=4, dec_width=96, dec_heads=4, dec_blocks=2, dec_head_width=64, dropout=0.0).eval(),
        FlatMotionCodec(stride=2, latent_dim=96, enc_width=64, enc_heads=4, dec_width=96, dec_heads=4, dec_blocks=2, dropout=0.0).eval(),
    ):
        with torch.no_grad():
            o_single = codec(x_short, m_short)
            o_batch = codec(x_batched, m_batched)
        z_diff = (o_single.enc.z[0] - o_batch.enc.z[0, :20]).abs().max().item()
        r_diff = (o_single.recon[0] - o_batch.recon[0, :40]).abs().max().item()
        assert z_diff < 1e-5, f"{codec.arch} latent padding leak: {z_diff}"
        assert r_diff < 1e-5, f"{codec.arch} recon padding leak: {r_diff}"


def test_local_latent_isolation_and_bottleneck_contract():
    torch.manual_seed(7)
    codec = PartedMotionCodec(
        stride=2, z_dims=(24, 24, 24, 24), enc_width=48, enc_heads=4,
        dec_width=64, dec_heads=4, dec_blocks=2, dec_head_width=48, dropout=0.0
    ).eval()
    x = torch.randn(2, 24, POSE_DIM)
    mask = make_length_mask(torch.tensor([16, 24]), max_len=24)

    # Perturb ONLY left hand channels (30:75)
    x_mod = x.clone()
    x_mod[:, :, 30:75] += 2.0

    with torch.no_grad():
        e1 = codec.encode(x, mask)
        e2 = codec.encode(x_mod, mask)
    # Local body & right hand latents are emitted BEFORE fusion -> zero change!
    assert (e1.z_parts["body"] - e2.z_parts["body"]).abs().max().item() == 0.0
    assert (e1.z_parts["rhand"] - e2.z_parts["rhand"]).abs().max().item() == 0.0
    # Left hand & coord MUST change!
    assert (e1.z_parts["lhand"] - e2.z_parts["lhand"]).abs().max().item() > 1e-3
    assert (e1.z_parts["coord"] - e2.z_parts["coord"]).abs().max().item() > 1e-3

    # Decoder takes ONLY (z, token_mask)
    with torch.no_grad():
        r_from_z = codec.decode(e1.z, e1.token_mask)
        r_full = codec(x, mask).recon
    assert torch.allclose(r_from_z, r_full, atol=1e-6)

    # With fusion_cross_part=False, coord does NOT see lhand changes
    codec_no_cross = PartedMotionCodec(
        stride=2, z_dims=(24, 24, 24, 24), fusion_cross_part=False,
        enc_width=48, enc_heads=4, dec_width=64, dec_heads=4, dec_blocks=2, dec_head_width=48, dropout=0.0
    ).eval()
    with torch.no_grad():
        nc1 = codec_no_cross.encode(x, mask)
        nc2 = codec_no_cross.encode(x_mod, mask)
    assert (nc1.z_parts["coord"] - nc2.z_parts["coord"]).abs().max().item() == 0.0


def test_architecture_ablations_vae_and_decoder_noise():
    x = torch.randn(2, 24, POSE_DIM)
    mask = make_length_mask(torch.tensor([20, 24]), max_len=24)

    # (ii) separate hands, no coord (32x3 = 96)
    c_ii = PartedMotionCodec(
        share_hand_trunk=False, use_coord=False, z_dims=(32, 32, 32, 0),
        enc_width=48, enc_heads=4, dec_width=64, dec_heads=4, dec_blocks=2, dec_head_width=48
    )
    assert c_ii.lhand_trunk is not c_ii.rhand_trunk
    assert c_ii.latent_dim == 96
    assert "coord" not in c_ii.z_slices
    assert c_ii(x, mask).recon.shape == (2, 24, POSE_DIM)

    # (iv) shared hands, with coord
    c_iv = PartedMotionCodec(
        share_hand_trunk=True, use_coord=True, z_dims=(24, 24, 24, 24),
        enc_width=48, enc_heads=4, dec_width=64, dec_heads=4, dec_blocks=2, dec_head_width=48
    )
    assert c_iv.lhand_trunk is c_iv.rhand_trunk
    assert c_iv.dec_res_lhand is c_iv.dec_res_rhand

    # VAE variant: stochastic in train, deterministic mean in eval, logvar clipped to [-12, 4]
    c_vae = PartedMotionCodec(
        kind="vae", z_dims=(16, 16, 16, 16),
        enc_width=48, enc_heads=4, dec_width=64, dec_heads=4, dec_blocks=2, dec_head_width=48
    )
    c_vae.train()
    o_tr = c_vae(x, mask)
    assert o_tr.enc.logvar is not None
    assert o_tr.enc.logvar.min().item() >= -12.0 - 1e-6
    assert o_tr.enc.logvar.max().item() <= 4.0 + 1e-6
    assert o_tr.enc.kl_loss is not None and o_tr.enc.kl_loss.item() >= 0.0
    assert not torch.allclose(o_tr.enc.z, o_tr.enc.mu)

    c_vae.eval()
    with torch.no_grad():
        o_ev = c_vae(x, mask)
    assert torch.equal(o_ev.enc.z, o_ev.enc.mu)

    # AE decoder noise injection changes z_decoded without altering clean enc.mu
    c_iv.train()
    o_noisy = c_iv(x, mask, decode_noise_std=0.05, decode_noise_prob=1.0)
    assert not torch.allclose(o_noisy.z_decoded, o_noisy.enc.mu)

    # Direct identity codec
    c_dir = DirectIdentityCodec()
    o_dir = c_dir(x, mask)
    assert o_dir.enc.z.shape == (2, 24, POSE_DIM)
    assert torch.equal(o_dir.recon[0, :20], x[0, :20])


def test_ssl_masked_view_teacher_and_ema_jepa():
    torch.manual_seed(13)
    codec = PartedMotionCodec(
        stride=2, z_dims=(16, 16, 16, 16),
        enc_width=48, enc_heads=4, dec_width=64, dec_heads=4, dec_blocks=2, dec_head_width=48,
    )
    x = torch.randn(4, 32, POSE_DIM)
    mask = make_length_mask(torch.tensor([24, 28, 32, 20]), max_len=32)

    drops, parts, aff_tok = sample_ssl_pose_mask(mask, stride=2)
    assert len(parts) == 4
    assert aff_tok.shape == (4, 16)
    assert aff_tok.any()

    enc_masked = codec.encode(x, mask, part_drop_masks=drops)
    assert enc_masked.fusion_tokens is not None

    # Teacher target mode
    pred_t = SSLMaskedPredictor(
        width=48, heads=4, target_mode="teacher", teacher_dims={"body": 32, "lhand": 32, "rhand": 32}
    )
    t_feats = {k: torch.randn(4, 16, 32) for k in ("body", "lhand", "rhand")}
    loss_t = pred_t.forward_teacher(
        enc_masked.fusion_tokens, enc_masked.token_mask, aff_tok, parts, t_feats
    )
    assert torch.isfinite(loss_t) and loss_t.item() > 0.0
    loss_t.backward()

    # EMA-JEPA target mode
    ema_codec = make_ema_codec_copy(codec)
    with torch.no_grad():
        enc_clean_ema = ema_codec.encode(x, mask)
    enc_masked2 = codec.encode(x, mask, part_drop_masks=drops)
    pred_j = SSLMaskedPredictor(width=48, heads=4, target_mode="ema_jepa")
    loss_j = pred_j.forward_ema_jepa(
        enc_masked2.fusion_tokens, enc_clean_ema.fusion_tokens, enc_masked2.token_mask, aff_tok, parts
    )
    assert torch.isfinite(loss_j) and loss_j.item() > 0.0
    loss_j.backward()
    update_ema_weights(ema_codec, codec, momentum=0.996)

    # Factory builder sanity
    built = build_codec({"arch": "parted", "kind": "ae", "stride": 2, "z_dims": [24, 24, 24, 24]})
    assert isinstance(built, PartedMotionCodec)
