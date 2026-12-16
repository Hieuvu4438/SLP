"""Tests for DurationPredictor, LatentStandardizer, LatentFlowDiT, ODE solvers, and REPA/REPA-E boundaries."""

from __future__ import annotations

import pytest
import torch

from methods.motion_alignment.data.pose import POSE_DIM, make_length_mask
from methods.motion_alignment.models import (
    DurationPredictor,
    LatentFlowDiT,
    LatentStandardizer,
    MaskAwareLatentBatchNorm,
    PartedMotionCodec,
    REPAHeads,
    compute_flow_step,
    compute_repa_e_flow_losses,
    integrate_ode,
    repa_lambda_schedule,
    sample_flow_latents,
    stable_sample_seed,
)


def test_duration_predictor_shapes_clipping_and_loss():
    head = DurationPredictor(text_dim=1024, lang_dim=32, hidden=256)
    assert head.net[0].in_features == 1057

    mean_text = torch.randn(4, 1024)
    lang_ids = torch.tensor([0, 1, 2, 0])
    n_text = torch.tensor([5, 12, 30, 8])
    targets = torch.tensor([40, 120, 400, 84])

    loss, q_hat = head.compute_loss(mean_text, lang_ids, n_text, targets)
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert q_hat.shape == (4,)

    pred_frames = head.predict_frames(mean_text, lang_ids, n_text)
    assert pred_frames.shape == (4,)
    assert ((pred_frames >= 40) & (pred_frames <= 400)).all()
    assert (pred_frames % 4 == 0).all()

    diag = DurationPredictor.diagnostics(pred_frames, targets)
    assert set(diag.keys()) == {"mae_frames", "bias_frames", "clip_low_rate", "clip_high_rate"}


def test_latent_standardizer_floor_and_group_whitening_roundtrip():
    torch.manual_seed(0)
    z_slices = {"body": slice(0, 8), "lhand": slice(8, 16), "rhand": slice(16, 24), "coord": slice(24, 32)}
    latents = [torch.randn(20, 32) for _ in range(10)]
    for z in latents:
        z[:, 0] = 3.5  # constant channel -> must hit floor 0.01
        # Correlate channels 1 and 2 to test whitening
        z[:, 2] = 0.8 * z[:, 1] + 0.2 * z[:, 2]

    for use_whiten in (False, True):
        stdz = LatentStandardizer(
            dim=32, std_floor=0.01, use_group_whitening=use_whiten, whitening_shrinkage=0.1, z_slices=z_slices
        )
        meta = stdz.fit_from_latents(latents, encoder_sha256="abc123")
        assert meta["num_tokens"] == 200
        assert meta["num_floored_channels"] >= 1
        assert stdz.scale[0].item() == pytest.approx(0.01)

        z_batch = torch.randn(2, 12, 32)
        mask = make_length_mask(torch.tensor([8, 12]), max_len=12)
        y = stdz.transform(z_batch, mask)
        # Padding MUST be zeroed AFTER standardization (not -mean/scale!)
        assert y[0, 8:].abs().max().item() == 0.0

        z_back = stdz.inverse(y, mask)
        assert z_back[0, 8:].abs().max().item() == 0.0
        assert torch.allclose(z_back[0, :8], z_batch[0, :8], atol=1e-5)
        assert torch.allclose(z_back[1, :12], z_batch[1, :12], atol=1e-5)


def test_flow_dit_zero_init_null_anti_leak_and_padding_independence():
    torch.manual_seed(3)
    flow = LatentFlowDiT(latent_dim=32, text_dim=64, width=64, heads=4, blocks=4, dropout=0.0).eval()

    x = torch.randn(2, 16, 32)
    t = torch.tensor([0.2, 0.7])
    mm = make_length_mask(torch.tensor([10, 16]), max_len=16)
    txt = torch.randn(2, 12, 64)
    tm = make_length_mask(torch.tensor([5, 12]), max_len=12)
    langs = torch.tensor([0, 2])

    # 1. Zero-initialized output projection gives exact 0 before training
    with torch.no_grad():
        v0 = flow(x, t, txt, tm, langs, mm)
    assert v0.abs().max().item() == 0.0

    # Perturb gates and output projection so flow is non-trivial
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(0.05 * torch.randn_like(p))

    # 2. Anti-leak null-token check: changing BOTH text content AND text mask length
    #    must produce IDENTICAL output when text_drop_mask=True!
    txt_alt = torch.randn(2, 20, 64) * 5.0
    tm_alt = make_length_mask(torch.tensor([18, 3]), max_len=20)
    drop_all = torch.tensor([True, True])
    with torch.no_grad():
        vu_1 = flow(x, t, txt, tm, langs, mm, text_drop_mask=drop_all)
        vu_2 = flow(x, t, txt_alt, tm_alt, langs, mm, text_drop_mask=drop_all)
    assert (vu_1 - vu_2).abs().max().item() < 1e-6, "Null branch leaked text content or length!"

    # 3. Padding independence in motion axis
    x_s = x[0:1, :10]
    mm_s = make_length_mask(torch.tensor([10]), max_len=10)
    x_b = x.clone()
    x_b[0, 10:] = 99.0  # garbage in padded tail
    with torch.no_grad():
        o_single = flow(x_s, t[0:1], txt[0:1, :5], tm[0:1, :5], langs[0:1], mm_s)
        o_batch = flow(x_b, t, txt, tm, langs, mm)
    assert (o_single[0] - o_batch[0, :10]).abs().max().item() < 1e-5


def test_ode_solvers_exactness_and_nfe_counts():
    torch.manual_seed(9)
    eps = torch.randn(2, 10, 16)
    y_true = torch.randn(2, 10, 16)
    mask = make_length_mask(torch.tensor([6, 10]), max_len=10)
    y_true = y_true * mask.unsqueeze(-1)
    eps = eps * mask.unsqueeze(-1)

    # Constant true velocity field v(x, t) = y_true - eps -> exact recovery
    def const_v(_x, _t):
        return y_true - eps
    for solver, steps, expected_nfe in [
        ("euler", 1, 1),
        ("euler", 5, 5),
        ("heun", 5, 10),
        ("rk4", 5, 20),
    ]:
        x1, nfe = integrate_ode(const_v, eps, steps=steps, solver=solver, prediction="velocity", mask=mask)
        assert nfe == expected_nfe
        assert torch.allclose(x1, y_true, atol=1e-5)

    # Constant true endpoint field y_hat(x, t) = y_true -> exact recovery, no NaN at final step
    def const_y(_x, _t):
        return y_true
    for steps in (1, 5):
        x1_e, nfe_e = integrate_ode(const_y, eps, steps=steps, solver="euler", prediction="endpoint", mask=mask)
        assert nfe_e == steps
        assert torch.isfinite(x1_e).all()
        assert torch.allclose(x1_e, y_true, atol=1e-5)

    # Check CFG branch evaluation counts and deterministic seeding
    flow = LatentFlowDiT(latent_dim=16, text_dim=32, width=32, heads=4, blocks=2, dropout=0.0).eval()
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(0.02 * torch.randn_like(p))
    txt = torch.randn(2, 6, 32)
    tm = make_length_mask(torch.tensor([4, 6]), max_len=6)
    langs = torch.tensor([0, 1])
    lens = torch.tensor([6, 10])
    cids = ["phoenix:val:a", "csl:val:b"]

    y1, _, st1 = sample_flow_latents(flow, txt, tm, langs, lens, clip_ids=cids, train_seed=0, steps=5, cfg=1.0)
    y2, _, st2 = sample_flow_latents(flow, txt, tm, langs, lens, clip_ids=cids, train_seed=0, steps=5, cfg=1.0)
    assert torch.equal(y1, y2)
    assert st1.nfe == 5 and st1.branch_evals == 5

    _, _, st_cfg = sample_flow_latents(flow, txt, tm, langs, lens, clip_ids=cids, train_seed=0, steps=5, cfg=1.5)
    assert st_cfg.nfe == 5 and st_cfg.branch_evals == 10
    assert stable_sample_seed("a", 0, 0) != stable_sample_seed("b", 0, 0)


def test_repa_and_repa_e_exact_gradient_boundaries():
    """Verify 05_flow.md §4 gradient table AFTER non-zero weight perturbation (avoiding fake zeros)."""
    torch.manual_seed(17)
    codec = PartedMotionCodec(
        stride=2, z_dims=(8, 8, 8, 8), enc_width=32, enc_heads=4,
        dec_width=32, dec_heads=4, dec_blocks=2, dec_head_width=32, dropout=0.0,
    )
    flow = LatentFlowDiT(latent_dim=32, text_dim=32, width=32, heads=4, blocks=6, dropout=0.0)
    t_dims = {"body": 16, "lhand": 16, "rhand": 16, "coord": 24}
    repa = REPAHeads(flow_width=32, teacher_dims=t_dims, time_ramp=0.25)

    # Perturb zero-initialized gates/projections so all active paths carry true non-zero gradients
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(0.05 * torch.randn_like(p))

    poses = torch.randn(2, 16, POSE_DIM)
    fmask = make_length_mask(torch.tensor([12, 16]), max_len=16)
    txt = torch.randn(2, 6, 32)
    tmask = make_length_mask(torch.tensor([4, 6]), max_len=6)
    langs = torch.tensor([0, 2])
    t_feats = {k: torch.randn(2, 8, d) for k, d in t_dims.items()}
    t_fixed = torch.tensor([0.5, 0.8])  # strictly > 0 so g(t) > 0 and t > 0 in x_t = (1-t)eps + t*y

    def _has_grad(mod) -> bool:
        return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())

    def _zero_all():
        codec.zero_grad(set_to_none=True)
        flow.zero_grad(set_to_none=True)
        repa.zero_grad(set_to_none=True)

    # --- Phase F1 (REPA): codec frozen -> ZERO grad on encoder ---
    _zero_all()
    with torch.no_grad():
        enc_f1 = codec.encode(poses, fmask)
    out_f1 = compute_flow_step(
        flow, enc_f1.mu, enc_f1.token_mask, txt, tmask, langs,
        repa_heads=repa, repa_layer=3, repa_weight=0.05, teacher_feats=t_feats, t=t_fixed,
    )
    out_f1["loss"].backward()
    assert not _has_grad(codec.body_trunk)
    assert _has_grad(flow.blocks[0]) and _has_grad(flow.blocks[5]) and _has_grad(repa)

    # --- Phase F2 (REPA-E): test EACH loss individually ---
    # 1. FM loss ONLY -> encoder gets ZERO grad, all flow blocks get NON-ZERO grad
    _zero_all()
    enc = codec.encode(poses, fmask)
    out_f2 = compute_repa_e_flow_losses(
        flow, repa, enc.mu, enc.token_mask, txt, tmask, langs, t_feats,
        repa_layer=3, stop_fm_at_encoder=True, t=t_fixed,
    )
    out_f2["l_fm"].backward()
    assert not _has_grad(codec.body_trunk), "FM MUST NOT send gradient to encoder in F2!"
    assert not _has_grad(codec.lhand_trunk), "FM MUST NOT send gradient to encoder in F2!"
    assert _has_grad(flow.blocks[0]) and _has_grad(flow.blocks[5]) and _has_grad(flow.out_proj)

    # 2. REPA-E loss ONLY -> encoder + blocks 0..2 + in_proj + repa get NON-ZERO grad;
    #    blocks 3..5 + out_proj + decoder get ZERO grad!
    _zero_all()
    enc = codec.encode(poses, fmask)
    out_f2 = compute_repa_e_flow_losses(
        flow, repa, enc.mu, enc.token_mask, txt, tmask, langs, t_feats,
        repa_layer=3, stop_fm_at_encoder=True, t=t_fixed,
    )
    out_f2["l_repa"].backward()
    assert _has_grad(codec.body_trunk), "REPA-E MUST send alignment gradient to encoder!"
    assert _has_grad(codec.lhand_trunk), "REPA-E MUST send alignment gradient to encoder!"
    assert not _has_grad(codec.dec_blocks), "REPA-E must NOT touch decoder!"
    assert _has_grad(flow.in_proj) and _has_grad(flow.blocks[0]) and _has_grad(flow.blocks[2])
    assert _has_grad(repa)
    assert not _has_grad(flow.blocks[3]) and not _has_grad(flow.blocks[5]) and not _has_grad(flow.out_proj)

    # Check REPA schedule & MaskAwareLatentBatchNorm
    assert repa_lambda_schedule(0, 100, weight=0.05) == pytest.approx(0.05)
    assert repa_lambda_schedule(30, 100, weight=0.05) == pytest.approx(0.05)
    assert repa_lambda_schedule(40, 100, weight=0.05) == pytest.approx(0.025)
    assert repa_lambda_schedule(50, 100, weight=0.05) == 0.0

    mbn = MaskAwareLatentBatchNorm(32)
    y_bn = mbn(enc.mu.detach(), enc.token_mask)
    assert y_bn[0, 6:].abs().max().item() == 0.0
    assert torch.isfinite(y_bn).all()
