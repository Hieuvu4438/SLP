"""Tests for training stages (codec, duration, flow F0/F1/F2, decoder FT), presets, and diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from methods.motion_alignment.data import (
    POSE_DIM,
    FrozenTextEncoder,
    MotionClipDataset,
    make_length_mask,
)
from methods.motion_alignment.diagnostics import (
    compute_latent_spectrum,
    cross_signer_retrieval,
    decoder_noise_sensitivity,
    paired_ratio_bootstrap,
    part_intervention_leakage,
    pc_band_substitution,
    text_shuffle_predictability,
)
from methods.motion_alignment.geometry import CodecReconstructionLoss
from methods.motion_alignment.models import (
    DurationPredictor,
    LatentFlowDiT,
    PartedMotionCodec,
    REPAHeads,
    SSLMaskedPredictor,
)
from methods.motion_alignment.teachers import PartGuidanceLoss, SigntokTextAlignmentLoss
from methods.motion_alignment.training import (
    ModelEMA,
    apply_experiment_preset,
    build_adamw,
    cosine_warmup_lr_factor,
    finetune_decoder_flow_error,
    fit_latent_standardizer,
    list_presets,
    train_codec,
    train_duration,
    train_flow,
    train_repa_e_joint,
)
from methods.motion_alignment.training.stages import _split_codec_encoder_decoder_params
from slp.data.base import Split


def _make_tiny_dataset(split_name: str = "train", n: int = 8) -> MotionClipDataset:
    rng = np.random.default_rng(10 if split_name == "train" else 20)
    inputs = [
        {
            "name": f"clip_{i}",
            "text": f"sentence number {i} hello world",
            "src": "phoenix" if i % 2 == 0 else "csl",
            "lang": "de_DGS" if i % 2 == 0 else "zh_CSL",
        }
        for i in range(n)
    ]
    targets = [rng.standard_normal((16 if i % 2 == 0 else 24, POSE_DIM)).astype(np.float32) * 0.2 for i in range(n)]
    sp = Split(inputs=inputs, targets=targets, meta={"source": "phoenix", "split": split_name})
    # Attach tiny fake teacher cache dict
    class _MemCache:
        def __init__(self):
            self.data = {}
            for i in range(n):
                src = inputs[i]["src"]
                s_len = len(targets[i]) // 2
                self.data[(src, split_name, inputs[i]["name"])] = {
                    "features": {
                        "body": torch.randn(s_len, 16),
                        "lhand": torch.randn(s_len, 16),
                        "rhand": torch.randn(s_len, 16),
                        "coord": torch.randn(s_len, 24),
                    },
                    "valid": True,
                }
        def get(self, k):
            return self.data.get(k)

    return MotionClipDataset([sp], teacher_cache=_MemCache())


def test_presets_optim_ema_and_param_partition():
    base_cfg = yaml.safe_load(Path("methods/motion_alignment/config.yaml").read_text())
    presets = list_presets()
    assert len(presets) >= 24
    for name in presets:
        c = apply_experiment_preset(base_cfg, name, budget="smoke")
        assert c["method"]["preset"] == name

    # Check warmup + cosine schedule
    assert cosine_warmup_lr_factor(0, 10, 100, 0.05) == pytest.approx(0.1)
    assert cosine_warmup_lr_factor(9, 10, 100, 0.05) == pytest.approx(1.0)
    assert cosine_warmup_lr_factor(99, 10, 100, 0.05) == pytest.approx(0.05)

    # Check every parameter in PartedMotionCodec is partitioned cleanly into encoder vs decoder
    codec = PartedMotionCodec(
        stride=2, z_dims=(8, 8, 8, 8), enc_width=32, enc_heads=4,
        dec_width=32, dec_heads=4, dec_blocks=2, dec_head_width=32,
    )
    enc_p, dec_p = _split_codec_encoder_decoder_params(codec)
    enc_ids = {id(p) for _, p in enc_p}
    dec_ids = {id(p) for _, p in dec_p}
    all_ids = {id(p) for p in codec.parameters()}
    assert enc_ids.isdisjoint(dec_ids)
    assert (enc_ids | dec_ids) == all_ids

    opt = build_adamw([([codec], 1e-3)], weight_decay=0.05, decay_bias_and_norm=False)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.05
    assert opt.param_groups[1]["weight_decay"] == 0.0

    # Dynamic EMA decay min(0.9999, (1+k)/(10+k))
    ema = ModelEMA(codec, decay=0.9999)
    d1 = ema.update(codec)
    assert d1 == pytest.approx(2.0 / 11.0)


def test_all_training_stages_smoke_end_to_end(tmp_path):
    torch.manual_seed(0)
    base_cfg = yaml.safe_load(Path("methods/motion_alignment/config.yaml").read_text())
    cfg = apply_experiment_preset(base_cfg, "A4", budget="smoke")
    hp = cfg["method"]
    hp["precision"] = "fp32"
    hp["codec"]["ssl_extra_view"]["enabled"] = True
    hp["codec"]["ssl_extra_view"]["start"] = 0
    hp["codec"]["ssl_extra_view"]["prob"] = 1.0
    hp["codec"]["text_align"]["enabled"] = True

    train_ds = _make_tiny_dataset("train", n=6)
    val_ds = _make_tiny_dataset("val", n=4)
    device = torch.device("cpu")

    codec = PartedMotionCodec(
        stride=2, z_dims=(8, 8, 8, 8), enc_width=32, enc_heads=4,
        dec_width=32, dec_heads=4, dec_blocks=2, dec_head_width=32, dropout=0.0,
    )
    rec_loss = CodecReconstructionLoss(torch.zeros(POSE_DIM), torch.ones(POSE_DIM), fk=None)
    t_dims = {"body": 16, "lhand": 16, "rhand": 16, "coord": 24}
    guide = PartGuidanceLoss(codec.z_dims_dict, t_dims, pairs_per_clip=8)
    text_enc = FrozenTextEncoder(backend="bytes", max_tokens=32, byte_dim=32)
    text_align = SigntokTextAlignmentLoss(latent_dim=32, text_dim=32, codec_stride=2)
    ssl_pred = SSLMaskedPredictor(width=32, heads=4, target_mode="ema_jepa")

    # Stage 1: Codec
    s1 = train_codec(
        codec, rec_loss, train_ds, val_ds, hp,
        device=device, seed=0, ckpt_dir=tmp_path,
        guidance_loss=guide, text_encoder=text_enc, text_align_loss=text_align, ssl_predictor=ssl_pred,
    )
    assert np.isfinite(s1["best_val_macro_l_rec"])
    assert (tmp_path / "codec_selected.pt").is_file()

    # Stage 2: Duration
    dur = DurationPredictor(text_dim=32, lang_dim=8, hidden=32)
    s2 = train_duration(dur, text_enc, train_ds, val_ds, hp, device=device, seed=0, ckpt_dir=tmp_path)
    assert np.isfinite(s2["best_val_macro_mae"])
    assert all(not p.requires_grad for p in dur.parameters())

    # Stage 2.5: Latent standardizer
    stdz = fit_latent_standardizer(codec, train_ds, device=device, microbatch=4)
    assert stdz.metadata["num_tokens"] > 0

    # Stage 3A: Flow F1 (REPA)
    hp["flow"]["repa"]["enabled"] = True
    flow = LatentFlowDiT(latent_dim=32, text_dim=32, width=32, heads=4, blocks=4, dropout=0.0)
    repa = REPAHeads(flow_width=32, teacher_dims=t_dims)
    s3 = train_flow(
        flow, codec, stdz, text_enc, train_ds, val_ds, hp,
        device=device, seed=0, ckpt_dir=tmp_path, repa_heads=repa,
    )
    assert np.isfinite(s3["best_val_fm"])

    # Stage 3B: REPA-E F2 joint adaptation
    hp["flow"]["joint"]["drift_check_interval"] = 2
    s3b = train_repa_e_joint(
        codec, flow, repa, stdz, rec_loss, text_enc, train_ds, val_ds, hp,
        device=device, seed=0, ema=s3["ema"], guidance_loss=guide,
    )
    assert s3b["rollbacks"] >= 0

    # Stage 3C: Decoder flow-error fine-tuning (encoder params MUST NOT change!)
    enc_p, dec_p = _split_codec_encoder_decoder_params(codec)
    enc_before = [p.detach().clone() for _, p in enc_p]
    ft_res = finetune_decoder_flow_error(
        codec, s3b["ema"].module, stdz, rec_loss, text_enc, train_ds, hp, device=device, seed=0,
    )
    assert np.isfinite(ft_res["final_dec_ft_loss"])
    for before, (_, after) in zip(enc_before, enc_p, strict=True):
        assert torch.equal(before, after), "Decoder FT must never modify encoder parameters!"


def test_all_diagnostic_probes():
    torch.manual_seed(5)
    # 1. Latent spectrum
    seqs = [torch.randn(16, 16) for _ in range(10)]
    spec = compute_latent_spectrum(seqs, std_floor=0.01)
    assert 1.0 < spec["effective_rank"] <= 16.0
    assert spec["temporal_roughness"] > 0.0

    # 2. Decoder noise sensitivity & 5. Part intervention leakage
    codec = PartedMotionCodec(
        stride=2, z_dims=(8, 8, 8, 8), enc_width=32, enc_heads=4,
        dec_width=32, dec_heads=4, dec_blocks=2, dec_head_width=32, dropout=0.0,
    ).eval()
    x = torch.randn(3, 16, POSE_DIM)
    fmask = make_length_mask(torch.tensor([12, 16, 16]), max_len=16)
    with torch.no_grad():
        enc = codec.encode(x, fmask)
    from methods.motion_alignment.models import LatentStandardizer

    stdz = LatentStandardizer(dim=32, z_slices=codec.z_slices)
    stdz.fit_from_latents([enc.mu[i, : int(enc.token_mask[i].sum())] for i in range(3)])
    sens = decoder_noise_sensitivity(codec, stdz, enc.mu, enc.token_mask, sigmas=(0.01, 0.05))
    assert sens["pose_rms_all_s0.05"] > sens["pose_rms_all_s0.01"]

    leak = part_intervention_leakage(codec, x, fmask)
    assert leak["hold_lhand_delta_z_body"] == 0.0
    assert leak["hold_lhand_delta_z_rhand"] == 0.0
    assert leak["hold_lhand_delta_z_lhand"] > 0.0

    # 3. Text-shuffle Q_p(t)
    flow = LatentFlowDiT(latent_dim=32, text_dim=32, width=32, heads=4, blocks=2, dropout=0.0).eval()
    txt = torch.randn(3, 6, 32)
    tmask = make_length_mask(torch.tensor([4, 6, 5]), max_len=6)
    langs = torch.tensor([0, 0, 0])
    q_res = text_shuffle_predictability(
        flow, stdz.transform(enc.mu, enc.token_mask), enc.token_mask, txt, tmask, langs,
        t_values=(0.25, 0.75), z_slices=codec.z_slices,
    )
    assert "Q_all_t0.25" in q_res and np.isfinite(q_res["Q_all_t0.25"])

    # 4. PC-band substitution exactness
    z_a = torch.randn(2, 8, 16)
    z_b = torch.randn(2, 8, 16)
    mu = z_a.reshape(-1, 16).mean(dim=0)
    _, _, vh = torch.linalg.svd(z_a.reshape(-1, 16) - mu, full_matrices=True)
    assert torch.allclose(pc_band_substitution(z_a, z_b, mu, vh, (0, 16)), z_b, atol=1e-5)
    assert torch.allclose(pc_band_substitution(z_a, z_b, mu, vh, (0, 0)), z_a, atol=1e-5)

    # 6. Cross-signer retrieval (identical pairs -> 100% R@1)
    pairs = [torch.randn(20, 16) for _ in range(12)]
    ret = cross_signer_retrieval(pairs, [p + 0.01 * torch.randn_like(p) for p in pairs], bins=(1, 4))
    assert ret["r1_bins4"] == 100.0

    # 7. Paired cluster ratio bootstrap
    rng = np.random.default_rng(0)
    base = {c: 8.0 + rng.normal(0, 0.2, size=(3, 20)) for c in ("phoenix", "csl", "how2sign")}
    cand = {c: 0.95 * base[c] for c in base}
    boot = paired_ratio_bootstrap(cand, base, n_boot=500, seed=0)
    assert boot["macro_ratio"] == pytest.approx(0.95, abs=1e-4)
    assert boot["ci_97_5"] < 1.0
