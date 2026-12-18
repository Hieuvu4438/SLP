"""Unit tests for Method 7: UniPropFlow (Continuous GET, Dual-Anchor Semantic Margin, Signer roundtrip)."""

from __future__ import annotations

import numpy as np
import torch

from methods.motion_alignment.a4_latent_flow import LatentStandardizer
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.propflow_sign import PropFlowTransducer, build_propflow_flow_head
from methods.motion_alignment.unipropflow import (
    UniPropFlowSigner,
    continuous_get_encoder_loss,
    dual_semantic_margin_loss,
    pack_unipropflow_checkpoint,
)


class _DummyFK(torch.nn.Module):
    """Lightweight differentiable FK stub matching DifferentiableSMPLXFK.forward_sparse signature."""

    def forward_sparse(self, poses: torch.Tensor, chunk: int = 1024):
        n = poses.shape[0]
        dev = poses.device
        # Differentiable linear projection of poses into fake 3D joints so gradients flow cleanly!
        w = torch.linspace(0.01, 0.05, 133, device=dev, dtype=poses.dtype)
        base = (poses * w).sum(dim=-1, keepdim=True)  # [N, 1]
        j76 = torch.zeros(n, 76, 3, device=dev, dtype=poses.dtype) + 0.1 * base[:, None]
        lh21 = torch.zeros(n, 21, 3, device=dev, dtype=poses.dtype) + 0.03 * base[:, None]
        rh21 = torch.zeros(n, 21, 3, device=dev, dtype=poses.dtype) + 0.03 * base[:, None]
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
