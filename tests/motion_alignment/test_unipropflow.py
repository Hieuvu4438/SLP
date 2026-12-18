"""Unit tests for Method 7: UniPropFlow (Continuous GET, Dual-Anchor Semantic Margin, Signer roundtrip)."""

from __future__ import annotations

import numpy as np
import torch

from methods.motion_alignment.a4_latent_flow import LatentStandardizer
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.propflow_sign import PropFlowTransducer, build_propflow_flow_head
from methods.motion_alignment.unipropflow import (
    UniPropFlowSigner,
    compute_realism_audit,
    continuous_get_encoder_loss,
    dual_semantic_margin_loss,
    energy_score_repulsion_loss,
    kinematic_envelope_loss,
    make_null_text,
    pack_unipropflow_checkpoint,
    sample_rollout_cfg,
)


class _DummyFK(torch.nn.Module):
    """Lightweight differentiable FK stub matching DifferentiableSMPLXFK.forward_sparse signature."""

    def forward_sparse(self, poses: torch.Tensor, chunk: int = 1024):
        dev = poses.device
        # Differentiable linear projection of poses into fake 3D joints so gradients flow cleanly!
        w = torch.linspace(0.01, 0.05, 133, device=dev, dtype=poses.dtype)
        base = (poses * w).sum(dim=-1, keepdim=True)  # [N, 1]
        jw = torch.linspace(0.0, 0.25, 76, device=dev, dtype=poses.dtype)[None, :, None]
        j76 = (jw * base[:, None]).expand(-1, 76, 3).clone()
        hw = torch.linspace(0.0, 0.05, 21, device=dev, dtype=poses.dtype)[None, :, None]
        lh21 = (hw * base[:, None]).expand(-1, 21, 3).clone()
        rh21 = (hw * base[:, None]).expand(-1, 21, 3).clone()
        # Non-degenerate palm triad (index_mcp=5, pinky_mcp=17)
        lh21[:, 5, 0] = 0.08
        lh21[:, 17, 1] = 0.06
        rh21[:, 5, 0] = 0.08
        rh21[:, 17, 1] = 0.06
        return j76, lh21, rh21


def test_continuous_get_encoder_loss_and_dual_semantic_margin():
    torch.manual_seed(0)
    codec_cfg = {"name": "part_vae", "stride": 2, "latent_dim": 96, "width": 64, "depth": 1}
    codec = build_codec(codec_cfg)
    # Freeze decoder strictly (Continuous GET updates ONLY encoder!)
    for n, p in codec.named_parameters():
        if n.startswith(("dec_", "readout")):
            p.requires_grad_(False)
    scale = LatentStandardizer(dim=96)
    fk = _DummyFK()

    x = torch.randn(2, 16, 133)
    fmask = torch.tensor([[1] * 12 + [0] * 4, [1] * 16], dtype=torch.bool)
    enc = codec.encode(x, fmask, sample_posterior=False)
    z_std = scale.transform(enc.mu, enc.token_mask)
    mu_anc = torch.randn_like(z_std)
    gt_st = {
        "body": torch.randn(2, 8, 12, 3) * 0.1,
        "lhand": torch.randn(2, 8, 21, 3) * 0.03,
        "rhand": torch.randn(2, 8, 21, 3) * 0.03,
        "wrist": torch.randn(2, 8, 5, 3) * 0.1,
        "palm": torch.nn.functional.normalize(torch.randn(2, 8, 2, 3), dim=-1),
    }

    out = continuous_get_encoder_loss(
        enc.mu,
        enc.mu.detach(),
        z_std,
        mu_anc,
        x,
        gt_st,
        fmask,
        enc.token_mask,
        codec,
        fk,
    )
    assert torch.isfinite(out["total"])
    out["total"].backward()

    # Verify encoder got non-zero finite gradients AND frozen decoder got ZERO gradients!
    enc_grads = [p.grad.abs().sum().item() for n, p in codec.named_parameters() if not n.startswith(("dec_", "readout")) and p.grad is not None]
    dec_grads = [p.grad for n, p in codec.named_parameters() if n.startswith(("dec_", "readout"))]
    assert len(enc_grads) > 0 and max(enc_grads) > 0.0
    assert all(g is None for g in dec_grads)

    # Verify Dual-Anchor + Rollout Global-Bank Contrastive Semantic Margin
    mu_t = torch.randn(2, 8, 96, requires_grad=True)
    y_r = torch.randn(2, 8, 96, requires_grad=True)
    bank_f = torch.randn(10, 12, 96)
    bank_l = torch.arange(10)
    sem = dual_semantic_margin_loss(mu_t, y_r, enc.token_mask, bank_f[:2], bank_l[:2], bank_f, bank_l, top_k_neg=4)
    assert torch.isfinite(sem["loss"]) and sem["loss"].item() >= 0.0
    sem["loss"].backward()
    assert mu_t.grad is not None and mu_t.grad.abs().sum().item() > 0.0
    assert y_r.grad is not None and y_r.grad.abs().sum().item() > 0.0


def test_unipropflow_pack_and_signer_roundtrip(tmp_path):
    torch.manual_seed(7)
    codec_cfg = {"name": "part_vae", "stride": 2, "latent_dim": 96, "width": 64, "depth": 1}
    codec = build_codec(codec_cfg)
    scale = LatentStandardizer(dim=96)
    meta = {"kind": "uni_v1"}
    uc_pt = tmp_path / "uni_codec.pt"
    torch.save(
        {
            "codec": codec.state_dict(),
            "standardizer": scale.state_dict(),
            "standardizer_meta": meta,
            "codec_cfg": codec_cfg,
            "text_cfg": {"backend": "bytes", "byte_dim": 32, "max_tokens": 32},
        },
        uc_pt,
    )

    arch = {"text_dim": 32, "width": 48, "heads": 4, "layers": 1, "text_layers": 1, "dropout": 0.0, "text_token_drop": 0.0}
    flow_arch = {"llm_dim": 48, "latent_dim": 96, "width": 48, "heads": 4, "layers": 1, "dropout": 0.0}
    tr = PropFlowTransducer(**arch).eval()
    fl = build_propflow_flow_head(width=48, heads=4, layers=1, dropout=0.0).eval()
    up_pt = tmp_path / "up.pt"
    torch.save({"transducer": tr.state_dict(), "flow_head": fl.state_dict(), "arch": arch, "flow_arch": flow_arch, "stats": meta, "seed": 0}, up_pt)

    bundle = tmp_path / "uni_bundle.pt"
    pack_unipropflow_checkpoint(uc_pt, up_pt, bundle, steps=4, use_feedback=False, use_elastic_duration=True)
    signer = UniPropFlowSigner(bundle, device="cpu")
    items = [
        {"name": "c1", "text": "hello world", "src": "phoenix", "lang": "de_DGS"},
        {"name": "c2", "text": "good morning sign", "src": "csl", "lang": "zh_CSL"},
    ]
    out1 = signer.generate(items, draw=0, batch_size=2)
    out2 = signer.generate(items, draw=0, batch_size=1)
    assert len(out1) == 2
    for a, b in zip(out1, out2, strict=True):
        assert a.ndim == 2 and a.shape[1] == 133 and np.isfinite(a).all()
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-4)

    # Also verify CFG bundle roundtrip works identically for batch=2 vs batch=1
    bundle_cfg = tmp_path / "uni_bundle_cfg.pt"
    pack_unipropflow_checkpoint(uc_pt, up_pt, bundle_cfg, steps=4, cfg_scale=1.25, use_feedback=False, use_elastic_duration=True)
    signer_cfg = UniPropFlowSigner(bundle_cfg, device="cpu")
    c1 = signer_cfg.generate(items, draw=0, batch_size=2)
    c2 = signer_cfg.generate(items, draw=0, batch_size=1)
    for a, b in zip(c1, c2, strict=True):
        assert a.shape == b.shape and np.isfinite(a).all() and np.allclose(a, b, atol=1e-4)


def test_anti_regression_to_mean_losses_and_realism_audit():
    torch.manual_seed(13)
    bsz, sl = 2, 12
    mask = torch.tensor([[1] * 10 + [0] * 2, [1] * 12], dtype=torch.bool)

    def _mk_state(amp: float = 1.0, offset: float = 0.0):
        t = torch.linspace(0.0, 2.5, sl)[None, :, None, None]
        body = torch.randn(bsz, 1, 12, 3) * 0.1 + amp * 0.15 * torch.sin(t + offset) * torch.randn(bsz, 1, 12, 3)
        wrist = torch.randn(bsz, 1, 5, 3) * 0.1 + amp * 0.20 * torch.cos(t + offset) * torch.randn(bsz, 1, 5, 3)
        lh = torch.randn(bsz, sl, 21, 3) * (0.04 * amp)
        rh = torch.randn(bsz, sl, 21, 3) * (0.04 * amp)
        lh[:, :, 5, 0] = 0.08
        lh[:, :, 17, 1] = 0.06
        rh[:, :, 5, 0] = 0.08
        rh[:, :, 17, 1] = 0.06
        return {"body": body, "wrist": wrist, "lhand": lh, "rhand": rh}

    gt = _mk_state(amp=1.0, offset=0.0)
    # 1. Identical trajectory -> zero envelope loss and amp ratios ~ 1.0
    env_same = kinematic_envelope_loss(gt, gt, mask)
    assert env_same["total"].item() < 1e-6
    assert abs(env_same["amp_wrist_ratio"].item() - 1.0) < 1e-4

    # 2. Mean-compressed trajectory (0.65x amplitude) -> strictly penalized & differentiable!
    shrunk = {k: (0.65 * v).detach().requires_grad_(True) for k, v in gt.items()}
    env_shrunk = kinematic_envelope_loss(shrunk, gt, mask, under_weight=0.65)
    assert env_shrunk["total"].item() > 0.15
    assert env_shrunk["amp_wrist_ratio"].item() < 0.70
    env_shrunk["total"].backward()
    assert shrunk["wrist"].grad is not None and shrunk["wrist"].grad.abs().sum().item() > 0.0

    # 3. Energy-Score repulsion: identical pair -> near-zero bonus; distinct pair -> strictly more negative!
    a_col = {k: v.detach().clone().requires_grad_(True) for k, v in gt.items()}
    b_col = {k: v.detach().clone().requires_grad_(True) for k, v in gt.items()}
    rep_col = energy_score_repulsion_loss(a_col, b_col, gt, mask, beta=0.22, cap_ratio=0.65)
    b_div = {k: (v + 0.05 * torch.ones_like(v)).detach().requires_grad_(True) for k, v in gt.items()}
    rep_div = energy_score_repulsion_loss(a_col, b_div, gt, mask, beta=0.22, cap_ratio=0.65)
    assert rep_div["loss"].item() < rep_col["loss"].item() - 1e-3
    rep_div["loss"].backward()
    assert a_col["wrist"].grad is not None and torch.isfinite(a_col["wrist"].grad).all()

    # 4. CFG identity at cfg_scale=1.0 & valid divergence at cfg_scale=1.35
    fl = build_propflow_flow_head(width=48, heads=4, layers=1, dropout=0.0).eval()
    zc = torch.randn(bsz, sl, 48)
    mc = torch.randn(bsz, sl, 96)
    zu = torch.randn(bsz, sl, 48)
    mu = torch.randn(bsz, sl, 96)
    noise = torch.randn(bsz, sl, 96)
    y_ref = fl.sample_rollout(zc, mc, mask, noise=noise, steps=4, use_feedback=False)
    y_c1 = sample_rollout_cfg(fl, zc, mc, mask, z_uncond=zu, mu_uncond=mu, cfg_scale=1.0, noise=noise, steps=4, use_feedback=False)
    y_c2 = sample_rollout_cfg(fl, zc, mc, mask, z_uncond=zu, mu_uncond=mu, cfg_scale=1.35, noise=noise, steps=4, use_feedback=False)
    assert torch.allclose(y_ref, y_c1, atol=1e-6)
    assert torch.isfinite(y_c2).all() and y_c2.shape == y_ref.shape
    ntxt, nmask = make_null_text(torch.randn(bsz, 6, 32), torch.ones(bsz, 6, dtype=torch.bool))
    assert ntxt.abs().sum().item() == 0.0 and nmask.sum().item() == bsz

    # 5. Realism audit detects 1.00 on GT vs <0.75 on compressed predictions + draw diversity
    fk = _DummyFK()
    g_seq = [np.random.randn(20, 133).astype(np.float32), np.random.randn(24, 133).astype(np.float32)]
    aud_gt = compute_realism_audit(g_seq, g_seq, fk, preds_draw2=g_seq, device="cpu")
    assert abs(aud_gt["amp_ratio_body"] - 1.0) < 1e-3 and aud_gt["draw_diversity_wrist_cm"] < 1e-4
    p_shrunk = [0.65 * s for s in g_seq]
    p_draw2 = [0.65 * s + 0.30 for s in g_seq]
    aud_sh = compute_realism_audit(p_shrunk, g_seq, fk, preds_draw2=p_draw2, device="cpu")
    assert aud_sh["amp_ratio_body"] < 0.72 and aud_sh["draw_diversity_wrist_cm"] > 0.1
