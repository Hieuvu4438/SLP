"""Comprehensive unit tests for CAF-Sign (methods/chereme_anchor_flow/)."""

from __future__ import annotations

import numpy as np
import torch

from methods.chereme_anchor_flow.codec import KinemaCheremeCodec, LatentStandardizer
from methods.chereme_anchor_flow.flow_llm import (
    CheremeAnchorFlowLLM,
    sample_smooth_gp_noise,
    sample_staggered_training_times,
    token_scale_ids,
)
from methods.chereme_anchor_flow.geometry import (
    KinemaSMPLX,
    axis_angle_to_matrix,
    extract_chereme_state,
    matrix_to_axis_angle,
    matrix_to_rot6d,
    pack_chereme_state,
    rot6d_to_matrix,
    unpack_chereme_state,
)
from methods.chereme_anchor_flow.objectives import (
    TrainOnlyContrastiveSignReader,
    chereme_bound_soft_dtw_divergence,
    compute_codec_loss,
    continuous_anchor_get_loss,
    extract_reader_3d_features,
    full_orientation_energy_score_loss,
    full_orientation_envelope_loss,
)
from slp.evaluation.smplx_fk import SMPLXJoints


def _tiny_qwen_cfg() -> dict:
    return {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
    }


def test_so3_6d_and_axis_angle_roundtrip_and_zero_grad():
    torch.manual_seed(0)
    aa = torch.randn(32, 3) * 0.8
    aa[0] = 0.0  # exact zero singularity check
    aa[1] = torch.tensor([1e-5, -1e-5, 2e-5])
    R = axis_angle_to_matrix(aa)
    d6 = matrix_to_rot6d(R).detach().requires_grad_(True)
    R2 = rot6d_to_matrix(d6)
    aa2 = matrix_to_axis_angle(R2)
    assert torch.allclose(R, R2, atol=1e-5)
    assert torch.allclose(aa, aa2, atol=1e-4)
    aa2.square().sum().backward()
    assert torch.isfinite(d6.grad).all()


def test_matrix_direct_fk_matches_official_soke_smplx():
    torch.manual_seed(7)
    x_norm = torch.randn(6, 133) * 0.5
    fk_ref = SMPLXJoints(device="cpu")
    fk_caf = KinemaSMPLX().eval()

    j_ref, lh_ref, rh_ref = fk_ref(x_norm.numpy())
    rot41, rot6d, expr, zero_m = fk_caf.soke_to_rotmats_and_expr(x_norm, normalised=True)
    j_caf, lh_caf, rh_caf = fk_caf.forward_from_rotmats(rot41, expr)

    assert (j_caf - j_ref[:, :76]).abs().max().item() < 1e-5
    assert (lh_caf - lh_ref).abs().max().item() < 1e-5
    assert (rh_caf - rh_ref).abs().max().item() < 1e-5

    # Roundtrip 6D + expr -> SOKE 133-D -> FK matches identically!
    x_back, rot41_back = fk_caf.rot6d_expr_to_soke(rot6d, expr, normalised=True)
    j_back, lh_back, rh_back = fk_caf.forward_from_rotmats(rot41_back, expr)
    assert (j_back - j_ref[:, :76]).abs().max().item() < 1e-5
    assert (x_back - x_norm).abs().max().item() < 1e-3


def test_chereme_state_pack_unpack_and_zero_dropout_detection():
    fk = KinemaSMPLX().eval()
    x_raw = torch.randn(2, 16, 133) * 0.2
    x_raw[0, 4:10, 30:75] = 0.0  # simulated CSL exact-zero left-hand dropout
    x_norm = fk.normalize(x_raw)
    fm = torch.ones(2, 16, dtype=torch.bool)
    fm[1, 12:] = False

    rot41, _, expr, zm = fk.soke_to_rotmats_and_expr(x_norm, normalised=True)
    assert zm[0, 4:10, 0].all() and not zm[0, 0:4, 0].any()
    j76, lh, rh = fk.forward_from_rotmats(rot41, expr)
    st = extract_chereme_state(j76, lh, rh, face_norm=x_norm[..., 120:133], zero_mask=zm, frame_mask=fm)
    assert (st["activity"][0, 4:10, 0] == 0.0).all()

    packed = pack_chereme_state(st)
    assert packed.shape == (2, 16, 211)
    st2 = unpack_chereme_state(packed)
    assert (st2["body"] - st["body"]).abs().max().item() < 1e-5
    assert (st2["palm_rot"] - st["palm_rot"]).abs().max().item() < 1e-5
    assert (st2["lhand_c"] - st["lhand_c"]).abs().max().item() < 1e-5


def test_codec_padding_invariance_and_loss_grads():
    torch.manual_seed(3)
    fk = KinemaSMPLX().eval()
    codec = KinemaCheremeCodec(stride=4, latent_dims=(8, 8, 8, 8), enc_width=32, dec_width=64, heads=4, dec_blocks=1, dropout=0.0).eval()

    x = torch.randn(2, 16, 133) * 0.3
    fm = torch.ones(2, 16, dtype=torch.bool)
    fm[1, 12:] = False
    x2 = x.clone()
    x2[1, 12:] = 99.0  # corrupt padded region

    z1, tm1, _ = codec.encode(x, fm, fk)
    z2, tm2, _ = codec.encode(x2, fm, fk)
    assert torch.equal(tm1, tm2)
    assert (z1[1, :3] - z2[1, :3]).abs().max().item() < 1e-4

    codec.train()
    lo = compute_codec_loss(codec, x, fm, fk, latent_noise_std=0.0)
    lo["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in codec.parameters() if p.grad is not None)


def test_staggered_flow_llm_caget_and_stage4_objectives():
    torch.manual_seed(5)
    fk = KinemaSMPLX().eval()
    codec = KinemaCheremeCodec(stride=4, latent_dims=(8, 8, 8, 8), enc_width=32, dec_width=64, heads=4, dec_blocks=1, dropout=0.0)
    scale = LatentStandardizer(dim=32)
    llm = CheremeAnchorFlowLLM(None, latent_dim=32, train_mode="full_transformer", qwen_config_override=_tiny_qwen_cfg())

    x = torch.randn(2, 16, 133) * 0.3
    fm = torch.ones(2, 16, dtype=torch.bool)
    tids = torch.randint(1, 100, (2, 8))
    tmask = torch.ones(2, 8, dtype=torch.bool)
    lg = torch.tensor([0, 1])

    # Smooth GP noise & staggered times
    gp = sample_smooth_gp_noise((2, 4, 32), device="cpu", ell=1.15)
    assert gp.shape == (2, 4, 32) and torch.isfinite(gp).all()
    assert token_scale_ids(6, torch.device("cpu")).tolist() == [0, 2, 1, 2, 0, 2]
    tm_mat = sample_staggered_training_times(4, 6, torch.device("cpu"))
    assert tm_mat.shape == (4, 6) and (tm_mat >= 0).all() and (tm_mat <= 1).all()

    # Rollout + Stage 4 losses
    pm = torch.ones(2, 4, dtype=torch.bool)
    s2m = torch.ones(2, 8, dtype=torch.bool)
    y_roll = llm.rollout_differentiable(tids, tmask, lg, pm, steps=6, detach_steps=2)
    dec = codec.decode(scale.inverse(y_roll, pm), pm, fk)
    j76, lh, rh = fk.forward_from_rotmats(dec.rot41[:, 0::2], dec.expr[:, 0::2])
    pst = extract_chereme_state(j76, lh, rh, face_norm=dec.pose_133[:, 0::2, 120:133], frame_mask=s2m)
    pst["activity"] = torch.sigmoid(dec.act_logits[:, 0::2])

    with torch.no_grad():
        gj, gl, gr = fk.forward_soke(x[:, 0::2])
        gst = extract_chereme_state(gj, gl, gr, face_norm=x[:, 0::2, 120:133], frame_mask=s2m)

    dtw_o = chereme_bound_soft_dtw_divergence(pst, gst, s2m, band=4, idle_arm_weight=0.20)
    env_o = full_orientation_envelope_loss(pst, gst, s2m)
    rep_o = full_orientation_energy_score_loss(pst, pst, gst, s2m)
    loss = dtw_o["soft_dtw"] + dtw_o["dynamics"] + env_o["total"] + rep_o["loss"]
    loss.backward()
    assert torch.isfinite(loss)

    # CA-GET: freeze LLM + decoder, update ONLY encoder
    llm.zero_grad(); codec.zero_grad()
    llm.requires_grad_(False)
    codec.set_decoder_trainable(False)
    codec.set_encoder_trainable(True)
    with torch.no_grad():
        z_ref, _, _ = codec.encode(x, fm, fk)
    lo_get = continuous_anchor_get_loss(codec, scale, llm, fk, x, fm, tids, tmask, lg, z_ref)
    lo_get["total"].backward()
    enc_has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in codec.encoder_parameters())
    dec_has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in codec.decoder_parameters())
    assert enc_has_grad and not dec_has_grad

    # Train-Only Contrastive Sign Reader
    reader = TrainOnlyContrastiveSignReader(text_dim=64, feat3d_dim=118, width=64, proj_dim=32, layers=1, heads=4)
    ht = torch.randn(4, 6, 64)
    f3 = extract_reader_3d_features({k: v.detach().repeat(2, *([1] * (v.ndim - 1))) for k, v in gst.items()})
    rc = reader.contrastive_loss(
        reader.encode_text(ht, torch.ones(4, 6, dtype=torch.bool)),
        torch.ones(4, 6, dtype=torch.bool),
        reader.encode_motion(f3, torch.ones(4, 8, dtype=torch.bool)),
        torch.ones(4, 8, dtype=torch.bool),
        torch.arange(4),
    )
    assert torch.isfinite(rc["loss"])


def test_progressive_lora_merge_exact_equivalence():
    torch.manual_seed(11)
    llm = CheremeAnchorFlowLLM(None, latent_dim=32, train_mode="lora", lora_r=8, lora_alpha=16.0, lora_dropout=0.0, qwen_config_override=_tiny_qwen_cfg()).eval()
    for n, p in llm.named_parameters():
        if "lora_b" in n:
            torch.nn.init.normal_(p, std=0.05)
    tids = torch.randint(1, 100, (2, 6))
    tmask = torch.ones(2, 6, dtype=torch.bool)
    lg = torch.tensor([0, 1])
    y_t = torch.randn(2, 4, 32)
    t_mat = torch.full((2, 4), 0.5)
    pm = torch.ones(2, 4, dtype=torch.bool)

    with torch.no_grad():
        out_before = llm.forward_flow(tids, tmask, lg, y_t, t_mat, pm)["x1_hat"]
    n_merged = llm.unlock_full_transformer()
    assert n_merged > 0 and llm.train_mode == "full_transformer"
    with torch.no_grad():
        out_after = llm.forward_flow(tids, tmask, lg, y_t, t_mat, pm)["x1_hat"]
    assert (out_before - out_after).abs().max().item() < 1e-4


def test_proprio_feedback_zero_init_and_exact_danskin_dtw():
    from methods.chereme_anchor_flow.flow_llm import make_proprio_feedback_fn
    from methods.chereme_anchor_flow.objectives import exact_danskin_dtw
    from slp.evaluation.metrics import dtw_cost

    torch.manual_seed(13)
    fk = KinemaSMPLX()
    codec = KinemaCheremeCodec(stride=4, latent_dims=(8, 8, 8, 8), enc_width=32, dec_width=32, heads=4, dec_blocks=1, dropout=0.0)
    scale = LatentStandardizer(dim=32)
    llm = CheremeAnchorFlowLLM(None, latent_dim=32, train_mode="full_transformer", qwen_config_override=_tiny_qwen_cfg()).eval()
    tids = torch.randint(1, 100, (2, 6))
    tmask = torch.ones(2, 6, dtype=torch.bool)
    lg = torch.tensor([0, 1])
    pm = torch.ones(2, 4, dtype=torch.bool)
    noise = torch.randn(2, 4, 32)

    with torch.no_grad():
        y0 = llm.sample(tids, tmask, lg, pm, steps=4, cfg_scale=1.0, noise=noise)
    llm.enable_proprio_feedback()
    prop_fn = make_proprio_feedback_fn(codec, scale, fk)
    with torch.no_grad():
        y1 = llm.sample(tids, tmask, lg, pm, steps=4, cfg_scale=1.0, noise=noise, proprio_fn=prop_fn)
    # Zero-init CL-PCF must be an exact mathematical identity at step 0!
    assert (y0 - y1).abs().max().item() < 1e-5

    # Verify gradients reach prop_in during differentiable rollout + exact Danskin DTW matches dtw_cost!
    llm.train()
    y_roll = llm.rollout_differentiable(tids, tmask, lg, pm, steps=4, detach_steps=1, proprio_fn=prop_fn)
    dec = codec.decode(scale.inverse(y_roll, pm), pm, fk)
    j76, lh21, rh21 = fk.forward_from_rotmats(dec.rot41[:, 0::2].reshape(-1, 41, 3, 3), dec.expr[:, 0::2].reshape(-1, 10))
    pst = extract_chereme_state(j76.view(2, 8, 76, 3), lh21.view(2, 8, 21, 3), rh21.view(2, 8, 21, 3))
    gst = {k: v.detach() + 0.02 * torch.randn_like(v) for k, v in pst.items()}
    s2m = torch.ones(2, 8, dtype=torch.bool)
    lo = chereme_bound_soft_dtw_divergence(pst, gst, s2m, gamma=0.06, idle_arm_weight=0.25, exact_dtw_weight=0.50)
    lo["soft_dtw"].backward()
    assert llm.prop_in is not None and any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in llm.prop_in.parameters())

    # Numerical parity check of exact_danskin_dtw vs reference dtw_cost
    c = torch.rand(2, 7, 7, requires_grad=True)
    lens = torch.tensor([7, 5])
    val = exact_danskin_dtw(c, lens)
    ref = 0.5 * (dtw_cost(c[0].detach().numpy())[0] / 7.0 + dtw_cost(c[1, :5, :5].detach().numpy())[0] / 5.0)
    assert abs(val.item() - ref) < 1e-5
    val.backward()
    assert c.grad is not None and torch.isfinite(c.grad).all() and c.grad.sum().item() > 0


def test_velocity_prediction_rectified_flow_cfg_and_rollout():
    torch.manual_seed(17)
    llm = CheremeAnchorFlowLLM(
        None, latent_dim=32, train_mode="full_transformer", pred_type="v", qwen_config_override=_tiny_qwen_cfg()
    )
    tids = torch.randint(1, 100, (2, 6))
    tmask = torch.ones(2, 6, dtype=torch.bool)
    lg = torch.tensor([0, 2])
    pm = torch.ones(2, 4, dtype=torch.bool)

    t_mat = sample_staggered_training_times(2, 4, torch.device("cpu"), logit_normal=True)
    assert (t_mat > 0.0).all() and (t_mat < 1.0).all()

    y_t = torch.randn(2, 4, 32)
    out = llm.forward_flow(tids, tmask, lg, y_t, t_mat, pm)
    assert "v_hat" in out and "x1_hat" in out
    assert torch.allclose(out["x1_hat"], y_t + (1.0 - t_mat.unsqueeze(-1)) * out["v_hat"], atol=1e-5)

    # Differentiable rollout + CFG sampling (must differ for cfg=1.0 vs cfg=2.0 from step 0!)
    y_roll = llm.rollout_differentiable(tids, tmask, lg, pm, steps=8, detach_steps=4)
    y_roll.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in llm.parameters())

    llm.eval()
    noise = torch.randn(2, 4, 32)
    with torch.no_grad():
        s1 = llm.sample(tids, tmask, lg, pm, steps=8, cfg_scale=1.0, noise=noise)
        s2 = llm.sample(tids, tmask, lg, pm, steps=8, cfg_scale=2.5, noise=noise)
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all()
    assert (s1 - s2).abs().max().item() > 1e-4


def test_mot_lora_strict_frozen_text_invariance_and_grad_ckpt():
    torch.manual_seed(19)
    llm = CheremeAnchorFlowLLM(
        None, latent_dim=32, train_mode="mot_lora", lora_r=8, lora_alpha=16.0, lora_dropout=0.0, qwen_config_override=_tiny_qwen_cfg()
    )
    # Perturb Motion-Expert lora_b weights substantially -> Text tokens MUST remain bit-exact invariant!
    for n, p in llm.named_parameters():
        if "lora_b" in n:
            torch.nn.init.normal_(p, std=0.25)
    llm.eval()

    tids = torch.randint(1, 100, (2, 6))
    tmask = torch.ones(2, 6, dtype=torch.bool)
    lg = torch.tensor([0, 2])
    pm = torch.ones(2, 4, dtype=torch.bool)

    with torch.no_grad():
        # Run text-only vs joint [Text | SEP | random huge noise] -> Text hidden states MUST be identical!
        txt_e = llm.qwen.embed_tokens(tids).float()
        h_text_only = llm._run_bidir_qwen(txt_e, tmask, mot_mask=None)
        huge_mot = torch.randn(2, 5, llm.dim) * 100.0
        inp = torch.cat([txt_e, huge_mot], dim=1)
        vmask = torch.ones(2, 11, dtype=torch.bool)
        mmask = torch.cat([torch.zeros(2, 6, dtype=torch.bool), torch.ones(2, 5, dtype=torch.bool)], dim=1)
        h_joint = llm._run_bidir_qwen(inp, vmask, mot_mask=mmask)
    assert (h_text_only - h_joint[:, :6]).abs().max().item() < 1e-5

    # Verify save/load roundtrip & grad-ckpt backward with zero grads on base Qwen3 weights/norms
    sd = llm.save_state_dict()
    assert not any(k.startswith("qwen.") and ".lora_" not in k for k in sd)
    llm2 = CheremeAnchorFlowLLM(
        None, latent_dim=32, train_mode="mot_lora", lora_r=8, lora_alpha=16.0, lora_dropout=0.0, qwen_config_override=_tiny_qwen_cfg()
    )
    llm2.load_saved_state_dict(sd)
    llm2.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm2.train()
    y_roll = llm2.rollout_differentiable(tids, tmask, lg, pm, steps=3, detach_steps=1)
    y_roll.square().mean().backward()
    # Verify forward_flow + predict_duration followed by backward works cleanly under grad_ckpt!
    fl = llm2.forward_flow(tids, tmask, lg, torch.randn(2, 4, 32), torch.full((2, 4), 0.5), pm)["x1_hat"]
    dur = llm2.predict_duration(tids, tmask, lg)["total_units"]
    (fl.square().mean() + dur.square().mean()).backward()
    has_lora_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in llm2.named_parameters() if ".lora_" in n)
    has_base_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in llm2.named_parameters() if n.startswith("qwen.") and ".lora_" not in n)
    assert has_lora_grad and not has_base_grad


def test_lexical_phase_anchor_zero_init_identity_and_grads():
    torch.manual_seed(23)
    llm = CheremeAnchorFlowLLM(
        None, latent_dim=32, train_mode="full_transformer", qwen_config_override=_tiny_qwen_cfg()
    ).eval()
    tids = torch.randint(1, 100, (2, 7))
    tmask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    lg = torch.tensor([0, 2])
    pm = torch.ones(2, 5, dtype=torch.bool)
    noise = torch.randn(2, 5, 32)
    tok_dur = torch.tensor([[1.0, 2.0, 0.5, 1.5, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 2.0, 0.5, 1.5, 1.0]])

    with torch.no_grad():
        y0 = llm.sample(tids, tmask, lg, pm, steps=4, cfg_scale=1.0, noise=noise)
    llm.enable_lexical_phase()
    with torch.no_grad():
        y1 = llm.sample(tids, tmask, lg, pm, steps=4, cfg_scale=1.0, noise=noise, tok_dur=tok_dur)
    # Strict zero-init identity at step 0!
    assert (y0 - y1).abs().max().item() < 1e-5

    # Perturb proj_out and verify CFG drop_text_mask zeroes out LPA cleanly + gradients flow to lpa_in
    assert llm.lpa_in is not None
    torch.nn.init.normal_(llm.lpa_in.proj_out[-1].weight, std=0.05)
    llm.train()
    y_roll = llm.rollout_differentiable(tids, tmask, lg, pm, steps=3, detach_steps=1, tok_dur=tok_dur)
    y_roll.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in llm.lpa_in.parameters())

    llm.eval()
    with torch.no_grad():
        phi = torch.linspace(0.1, 0.9, 5).unsqueeze(0).expand(2, -1)
        emb = llm.qwen.embed_tokens(tids).float()
        dropped = llm.lpa_in(emb, tmask, phi, pm, tok_dur=tok_dur, drop_text_mask=torch.tensor([True, False]))
    assert dropped[0].abs().max().item() == 0.0 and dropped[1].abs().max().item() > 1e-4


def test_arm_chain_v2_codec_and_smcc_adaptive_anchor_flow():
    from methods.chereme_anchor_flow.flow_llm import adaptive_salience_schedule, sample_salience_training_times
    from methods.chereme_anchor_flow.geometry import compute_smcc_anchor_salience
    from methods.chereme_anchor_flow.objectives import salience_pgl_loss

    torch.manual_seed(29)
    fk = KinemaSMPLX().eval()
    codec = KinemaCheremeCodec(
        stride=4, latent_dims=(8, 8, 8, 8), enc_width=32, dec_width=64, heads=4, dec_blocks=1, dropout=0.0, arm_chain_v2=True
    )
    x = torch.randn(2, 16, 133) * 0.25
    fm = torch.ones(2, 16, dtype=torch.bool)
    lo = compute_codec_loss(codec, x, fm, fk, latent_noise_std=0.0)
    lo["total"].backward()
    assert codec.up_arm is not None and any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in codec.up_arm.parameters())
    assert all(torch.isfinite(p.grad).all() for p in codec.parameters() if p.grad is not None)

    # Verify SMCC adaptive salience & content-adaptive staggered ODE schedule
    with torch.no_grad():
        j76, lh21, rh21 = fk.forward_soke(x)
        st = extract_chereme_state(j76, lh21, rh21, frame_mask=fm)
        sal_gt = compute_smcc_anchor_salience(st, fm, pool_stride=4)
    assert sal_gt.shape == (2, 4) and (sal_gt > 0.0).all() and (sal_gt < 1.0).all()
    t_tr = sample_salience_training_times(sal_gt)
    assert t_tr.shape == (2, 4) and (t_tr >= 0.0).all() and (t_tr <= 0.96).all()
    sched = adaptive_salience_schedule(sal_gt, steps=6)
    assert sched.shape == (7, 2, 4) and (sched[0] == 0.0).all() and (sched[-1] == 1.0).all()

    # Verify end-to-end adaptive anchor flow LLM forward, salience PGL, and detach_steps=0 rollout + finger_aux_share!
    llm = CheremeAnchorFlowLLM(
        None, latent_dim=32, train_mode="full_transformer", use_adaptive_anchors=True, qwen_config_override=_tiny_qwen_cfg()
    )
    tids = torch.randint(1, 100, (2, 6))
    tmask = torch.ones(2, 6, dtype=torch.bool)
    lg = torch.tensor([0, 2])
    pm = torch.ones(2, 4, dtype=torch.bool)
    dur_o = llm.predict_duration(tids, tmask, lg)
    assert "h_text" in dur_o and dur_o["h_text"].shape == (2, 6, 64)
    sal_out = llm.predict_anchor_salience(tids, tmask, pm, tok_dur=dur_o["tok_dur"], h_text=dur_o["h_text"])
    assert sal_out["prob"].std().item() > 0.20, "z-scored salience must preserve full staggering contrast"
    l_pgl = salience_pgl_loss(sal_out["logits"], sal_gt, pm)
    y_roll = llm.rollout_differentiable(tids, tmask, lg, pm, steps=4, detach_steps=0, tok_dur=dur_o["tok_dur"], h_text=dur_o["h_text"])
    dec = codec.decode(y_roll, pm, fk)
    j76_p, lh_p, rh_p = fk.forward_from_rotmats(dec.rot41[:, 0::2].reshape(-1, 41, 3, 3), dec.expr[:, 0::2].reshape(-1, 10))
    pst = extract_chereme_state(j76_p.view(2, 8, 76, 3), lh_p.view(2, 8, 21, 3), rh_p.view(2, 8, 21, 3))
    gst = {k: v.detach() + 0.02 * torch.randn_like(v) for k, v in pst.items()}
    s2m = torch.ones(2, 8, dtype=torch.bool)
    dtw_o = chereme_bound_soft_dtw_divergence(pst, gst, s2m, finger_aux_share=0.22, exact_dtw_weight=0.50)
    env_o = full_orientation_envelope_loss(pst, gst, s2m)
    (dtw_o["soft_dtw"] + env_o["total"] + l_pgl).backward()
    assert llm.sal_emb is not None and any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in llm.sal_emb.parameters())
    assert llm.lpa_in is not None and any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in llm.lpa_in.sal_head.parameters())
