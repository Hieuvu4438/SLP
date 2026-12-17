"""Unit tests verifying exact math and invariants of KineFlow-LLM (Method 5)."""

from __future__ import annotations

import copy

import torch
from transformers import Qwen3Config

from methods.motion_alignment.kineflow_llm import (
    PROPRIO_3D_DIM,
    ArticulatedKinematicFlowHead,
    ElasticDurationField,
    Qwen3BidirectionalSignBackbone,
    anchor_latent_objective,
    articulated_self_flow_loss,
    extract_proprioceptive_3d,
    rollout_semantic_margin_loss,
)


def _tiny_qwen_cfg() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )


def test_bidirectional_qwen_attention_is_noncausal_and_padding_invariant():
    torch.manual_seed(0)
    bb = Qwen3BidirectionalSignBackbone(
        model_path=None,
        qwen_config=_tiny_qwen_cfg(),
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        trans_width=48,
        trans_heads=4,
        trans_layers=2,
        trans_dropout=0.0,
        base_dtype=torch.float32,
    ).eval()

    ids = torch.tensor([[5, 10, 15, 20, 0, 0], [5, 10, 15, 20, 30, 40]])
    tmask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    lang = torch.tensor([0, 1])
    mmask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    with torch.no_grad():
        # 1. Exact padding invariance: sample 0 inside batch=2 == sample 0 unpadded batch=1
        h_b, dur_b = bb.encode_text_duration(ids, tmask, lang)
        h_s, dur_s = bb.encode_text_duration(ids[:1, :4], tmask[:1, :4], lang[:1])
        assert (h_b[0, :4] - h_s[0]).abs().max().item() < 1e-4
        assert abs(dur_b["total_dur"][0].item() - dur_s["total_dur"][0].item()) < 1e-4

        st_b = bb.forward_states(ids, tmask, lang, mmask, text_phase=dur_b["psi"])
        st_s = bb.forward_states(ids[:1, :4], tmask[:1, :4], lang[:1], mmask[:1, :5], text_phase=dur_s["psi"])
        assert (st_b["z_llm"][0, :5] - st_s["z_llm"][0]).abs().max().item() < 1e-4
        assert (st_b["mu_anchor"][0, :5] - st_s["mu_anchor"][0]).abs().max().item() < 1e-4

        # 2. Prove TRUE bidirectional attention (non-causal!): mutating token 3 MUST change h_text[0]
        ids_mut = ids[:1, :4].clone()
        ids_mut[0, 3] = 99
        h_mut, _ = bb.encode_text_duration(ids_mut, tmask[:1, :4], lang[:1])
        diff_tok0 = (h_mut[0, 0] - h_s[0, 0]).abs().max().item()
        assert diff_tok0 > 1e-3, f"Expected bidirectional dependence on future token, got diff={diff_tok0}"


def test_elastic_duration_field_monotonicity_and_trainable_state_roundtrip():
    torch.manual_seed(1)
    bb = Qwen3BidirectionalSignBackbone(
        model_path=None,
        qwen_config=_tiny_qwen_cfg(),
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        trans_width=48,
        trans_heads=4,
        trans_layers=2,
        trans_dropout=0.0,
        base_dtype=torch.float32,
    )
    ids = torch.randint(1, 200, (2, 8))
    tmask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    lang = torch.tensor([0, 1])

    h_text, dur = bb.encode_text_duration(ids, tmask, lang)
    assert (dur["tok_dur"][0, 5:] == 0.0).all()
    assert (dur["tok_dur"][0, :5] >= 0.0).all()
    # Elastic phase coordinates must be monotonically non-decreasing on valid tokens and inside [0, 1]
    psi0 = dur["psi"][0, :5]
    assert (psi0[1:] >= psi0[:-1] - 1e-6).all()
    assert (psi0 >= 0.0).all() and (psi0 <= 1.0).all()

    loss = ElasticDurationField.compute_loss(dur, torch.tensor([40.0, 62.0]), tmask)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in bb.duration_field.parameters())

    # Trainable state dict must exclude frozen base weights and restore identical forward outputs
    tr_sd = bb.trainable_state_dict()
    assert not any(k.endswith(".base.weight") for k in tr_sd)
    bb2 = copy.deepcopy(bb).eval()
    bb.eval()
    bb2.load_trainable_state_dict(tr_sd)
    with torch.no_grad():
        _, d1 = bb.encode_text_duration(ids, tmask, lang)
        _, d2 = bb2.encode_text_duration(ids, tmask, lang)
        assert torch.allclose(d1["total_dur"], d2["total_dur"], atol=1e-5)


def test_kinematic_flow_self_flow_rollout_and_proprioceptive_feedback():
    torch.manual_seed(2)
    bb = Qwen3BidirectionalSignBackbone(
        model_path=None,
        qwen_config=_tiny_qwen_cfg(),
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        trans_width=48,
        trans_heads=4,
        trans_layers=2,
        trans_dropout=0.0,
        base_dtype=torch.float32,
    )
    flow = ArticulatedKinematicFlowHead(
        llm_dim=48, latent_dim=96, width=64, heads=4, layers=2, dropout=0.0, sigma_body=0.4, sigma_hand=0.7
    )
    ema_flow = copy.deepcopy(flow).eval()

    ids = torch.randint(1, 200, (2, 6))
    tmask = torch.ones(2, 6, dtype=torch.bool)
    lang = torch.tensor([0, 1])
    mmask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    y_clean = torch.randn(2, 8, 96) * mmask.float().unsqueeze(-1)

    # Proprioceptive 3D feature extractor check
    j76 = torch.randn(2, 8, 76, 3) * 0.2
    lh21 = torch.randn(2, 8, 21, 3) * 0.05
    rh21 = torch.randn(2, 8, 21, 3) * 0.05
    prop = extract_proprioceptive_3d(j76, lh21, rh21, mmask)
    assert prop.shape == (2, 8, PROPRIO_3D_DIM)
    assert torch.isfinite(prop).all()
    assert (prop[0, 6:] == 0.0).all()

    # Anchor + 3D readout scale verification + Articulated Self-Flow training step
    from methods.motion_alignment.articulated_bridge_field.bridge_path import fit_articulator_readouts

    b_pts = torch.randn(2, 8, 36) * 0.2 + 0.5
    h_pts = torch.randn(2, 8, 36) * 0.05
    readouts = fit_articulator_readouts(y_clean.reshape(-1, 96), b_pts.reshape(-1, 36), h_pts.reshape(-1, 36))
    a_gt = anchor_latent_objective(y_clean, y_clean, mmask, readouts=readouts, body_pts=b_pts, hand_pts=h_pts)
    assert a_gt["pos"].item() < 1e-5 and a_gt["geo"].item() < 1.5

    st = bb.forward_states(ids, tmask, lang, mmask)
    a_out = anchor_latent_objective(st["mu_anchor"], y_clean, mmask, readouts=readouts, body_pts=b_pts, hand_pts=h_pts)
    sf_out = articulated_self_flow_loss(
        flow, ema_flow, y_clean, st["z_llm"], st["mu_anchor"], mmask, p_asym=0.5, rep_weight=0.15, proprio_3d=prop
    )
    assert torch.isfinite(a_out["total"]) and torch.isfinite(sf_out["total"])

    # Differentiable 4-step rollout + global-bank semantic margin loss
    y_roll = flow.sample_rollout(st["z_llm"], st["mu_anchor"], mmask, steps=4, use_feedback=False)
    assert y_roll.shape == (2, 8, 96) and torch.isfinite(y_roll).all()
    assert (y_roll[0, 6:] == 0.0).all()

    bank_f = torch.randn(12, 12, 96)
    bank_l = torch.arange(12)
    sem = rollout_semantic_margin_loss(y_roll, mmask, bank_f[:2], bank_l[:2], bank_f, bank_l, top_k_neg=4)
    assert torch.isfinite(sem["loss"]) and sem["loss"].item() >= 0.0

    total = a_out["total"] + sf_out["total"] + 0.1 * sem["loss"]
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in flow.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in bb.named_parameters() if "lora_b" in n)
