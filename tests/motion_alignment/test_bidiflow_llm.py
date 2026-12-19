"""Unit tests for BiDiFlow-LLM (28-layer Bidirectional Qwen3 Continuous Masked Flow + Smooth GP Prior)."""

from __future__ import annotations

import torch

from methods.motion_alignment.bidiflow_llm import (
    PATCH_DIM,
    BiDiFlowLLM,
    pack_stride4_patches,
    sample_smooth_gp_noise,
    unpack_stride4_patches,
)


def test_smooth_gp_prior_and_bidiflow_padding_invariance_and_sampling():
    torch.manual_seed(0)
    # 1. Smooth GP noise has unit marginal variance AND strong positive lag-1 autocorrelation (kills white-noise jitter!)
    gp = sample_smooth_gp_noise((32, 40, 64), device="cpu", ell=1.15)
    var = gp[:, 4:-4].var().item()
    corr1 = (gp[:, 4:-5] * gp[:, 5:-4]).mean().item() / max(var, 1e-6)
    assert 0.85 < var < 1.15 and corr1 > 0.65

    # 2. Pack/unpack stride-4 patches preserves exact stride-2 latents
    y = torch.randn(2, 11, 96)
    mm = torch.tensor([[1] * 7 + [0] * 4, [1] * 11], dtype=torch.bool)
    p, pm, tm = pack_stride4_patches(y, mm)
    assert p.shape == (2, 6, PATCH_DIM) and pm[0].tolist() == [True, True, True, True, False, False]
    y_back = unpack_stride4_patches(p, 11)
    assert torch.allclose(y_back[0, :7], y[0, :7], atol=1e-6)

    # 3. Bidirectional Qwen3 padding invariance (batch=2 vs batch=1 matches bit-for-bit!)
    tiny_qcfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }
    model = BiDiFlowLLM(None, lora_r=4, lora_alpha=8.0, lora_dropout=0.0, qwen_config_override=tiny_qcfg).eval()
    tids = torch.randint(1, 100, (2, 8))
    tmask = torch.tensor([[1] * 5 + [0] * 3, [1] * 8], dtype=torch.bool)
    lang = torch.tensor([0, 1])
    t_mat = torch.full((2, 6), 0.35)

    out_b = model.forward_flow(tids, tmask, lang, p, t_mat, pm)
    out_0 = model.forward_flow(tids[:1, :5], tmask[:1, :5], lang[:1], p[:1, :4], t_mat[:1, :4], pm[:1, :4])
    assert torch.allclose(out_b["x1_hat"][0, :4], out_0["x1_hat"][0], atol=1e-4)

    # 4. Trainable state dict excludes frozen base Qwen weights and roundtrips cleanly
    sd = model.trainable_state_dict()
    assert not any(k.startswith("qwen.") and ".lora_" not in k for k in sd)
    model.load_trainable_state_dict(sd)

    # 5. End-to-end sampling with Limited-Interval CFG + duration prediction
    dur = model.predict_duration(tids, tmask, lang)
    assert dur["total_dur"].shape == (2,) and torch.isfinite(dur["total_dur"]).all()
    y_gen = model.sample(tids, tmask, lang, pm, steps=6, cfg_scale=1.75, seed=7)
    assert y_gen.shape == (2, 6, PATCH_DIM) and torch.isfinite(y_gen).all()
    assert y_gen[0, 4:].abs().sum().item() == 0.0

    # 6. Differentiable rollout matches cfg=1.0 sample bit-for-bit AND backprops with gradient checkpointing
    eps = sample_smooth_gp_noise((2, 6, PATCH_DIM), device="cpu", ell=1.15)
    y_samp = model.sample(tids, tmask, lang, pm, steps=4, cfg_scale=1.0, noise=eps)
    y_diff = model.rollout_differentiable(tids, tmask, lang, pm, steps=4, noise=eps)
    assert torch.allclose(y_samp, y_diff, atol=1e-5)

    model.train()
    model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    y_tr = model.rollout_differentiable(tids, tmask, lang, pm, steps=4, noise=eps)
    y_tr.square().mean().backward()
    lora_grads = [p.grad.abs().sum().item() for n, p in model.named_parameters() if ".lora_" in n and p.grad is not None]
    assert lora_grads and max(lora_grads) > 0.0

    # 7. MoGeFi 3D Geometric Feedback adapter: zero-init identity loading from non-geo ckpt + gradient flow
    model_geo = BiDiFlowLLM(
        None, lora_r=4, lora_alpha=8.0, lora_dropout=0.0, use_geo_feedback=True, geo_dim=150, qwen_config_override=tiny_qcfg
    ).eval()
    model_geo.load_state_dict(model.state_dict(), strict=False)
    model_geo.load_trainable_state_dict(sd, allow_new_geo=True)
    dummy_geo = lambda x1: torch.ones(x1.shape[0], x1.shape[1], 300)  # noqa: E731
    y_geo0 = model_geo.sample(tids, tmask, lang, pm, steps=4, cfg_scale=1.0, noise=eps, geo_fn=dummy_geo)
    assert torch.allclose(y_geo0, y_samp, atol=1e-5)  # exact identity at zero-init!

    model_geo.train()
    y_geo_tr = model_geo.rollout_differentiable(tids, tmask, lang, pm, steps=4, noise=eps, geo_fn=dummy_geo)
    y_geo_tr.square().mean().backward()
    geo_grads = [p.grad.abs().sum().item() for p in model_geo.geo_in.parameters() if p.grad is not None]
    assert geo_grads and max(geo_grads) > 0.0
