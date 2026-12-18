"""Unit tests for Method 8: LexiPropFlow (Lexical-Scale Attention, Saliency, Windowed Envelope, Signer)."""

from __future__ import annotations

import numpy as np
import torch

from methods.motion_alignment.a4_latent_flow import LatentStandardizer
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.lexipropflow import (
    LexiPropFlowSigner,
    LexiPropFlowTransducer,
    build_lexipropflow_flow_head,
    compute_kinematic_saliency,
    windowed_kinematic_envelope_loss,
    pack_lexipropflow_checkpoint,
)


def test_lexipropflow_transducer_padding_invariance_and_saliency_windowed_env():
    torch.manual_seed(0)
    tr = LexiPropFlowTransducer(text_dim=32, width=48, heads=4, layers=2, text_layers=1, dropout=0.0, text_token_drop=0.0).eval()
    txt = torch.randn(2, 10, 32)
    tmask = torch.tensor([[1] * 6 + [0] * 4, [1] * 10], dtype=torch.bool)
    mmask = torch.tensor([[1] * 12 + [0] * 4, [1] * 16], dtype=torch.bool)
    lang = torch.tensor([0, 1])

    h_b, dur_b = tr.encode_text(txt, tmask, lang)
    st_b = tr.decode_states(h_b, tmask, lang, mmask, text_phase=dur_b["psi"])

    # Batch=1 slice must match batch=2 identically (zero padding leakage in MultiScaleTextConv & LexicalScaleCrossAttention!)
    h_0, dur_0 = tr.encode_text(txt[:1, :6], tmask[:1, :6], lang[:1])
    st_0 = tr.decode_states(h_0, tmask[:1, :6], lang[:1], mmask[:1, :12], text_phase=dur_0["psi"])
    assert torch.allclose(st_b["mu_anchor"][0, :12], st_0["mu_anchor"][0], atol=1e-4)

    # Saliency weights: bounded, finite, mean ~ 1.0 over valid tokens
    bsz, sl = 2, 36
    m = torch.tensor([[1] * 30 + [0] * 6, [1] * 36], dtype=torch.bool)
    t = torch.linspace(0.0, 4.0, sl)[None, :, None, None]
    gt = {
        "body": 0.15 * torch.sin(t) * torch.randn(bsz, 1, 12, 3),
        "wrist": 0.20 * torch.cos(t) * torch.randn(bsz, 1, 5, 3),
        "lhand": torch.randn(bsz, sl, 21, 3) * 0.04,
        "rhand": torch.randn(bsz, sl, 21, 3) * 0.04,
    }
    for k in ("lhand", "rhand"):
        gt[k][:, :, 5, 0] = 0.08
        gt[k][:, :, 17, 1] = 0.06
    sal = compute_kinematic_saliency(gt, m)
    assert sal.shape == (bsz, sl) and torch.isfinite(sal).all()
    assert abs(sal[0, :30].mean().item() - 1.0) < 1e-4
    assert sal[0, 30:].abs().sum().item() == 0.0

    # Windowed envelope: zero on identical, strictly positive & differentiable when local middle window is chest-collapsed!
    env_id = windowed_kinematic_envelope_loss(gt, gt, m, window=16, stride=8)
    assert env_id["total"].item() < 1e-5
    shrunk = {k: (v.clone() * 0.65).detach().requires_grad_(True) for k, v in gt.items()}
    env_sh = windowed_kinematic_envelope_loss(shrunk, gt, m, window=16, stride=8)
    assert env_sh["total"].item() > 0.15 and "local_env" in env_sh
    env_sh["total"].backward()
    assert shrunk["wrist"].grad is not None and shrunk["wrist"].grad.abs().sum().item() > 0.0


def test_lexipropflow_pack_and_signer_roundtrip(tmp_path):
    torch.manual_seed(5)
    codec_cfg = {"name": "part_vae", "stride": 2, "latent_dim": 96, "width": 64, "depth": 1}
    codec = build_codec(codec_cfg)
    scale = LatentStandardizer(dim=96)
    meta = {"kind": "lexi_v1"}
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
    tr = LexiPropFlowTransducer(**arch).eval()
    fl = build_lexipropflow_flow_head(width=48, heads=4, layers=1, dropout=0.0).eval()
    lp_pt = tmp_path / "lp.pt"
    torch.save({"transducer": tr.state_dict(), "flow_head": fl.state_dict(), "arch": arch, "flow_arch": flow_arch, "stats": meta, "seed": 0}, lp_pt)

    bundle = tmp_path / "lexi_bundle.pt"
    pack_lexipropflow_checkpoint(uc_pt, lp_pt, bundle, steps=4, cfg_scale=1.15, mbr_k=1, use_feedback=False)
    signer = LexiPropFlowSigner(bundle, device="cpu")
    items = [
        {"name": "c1", "text": "hello world", "src": "phoenix", "lang": "de_DGS"},
        {"name": "c2", "text": "long sentence with many tokens here", "src": "csl", "lang": "zh_CSL"},
    ]
    out1 = signer.generate(items, draw=0, batch_size=2)
    out2 = signer.generate(items, draw=0, batch_size=1)
    assert len(out1) == 2
    for a, b in zip(out1, out2, strict=True):
        assert a.ndim == 2 and a.shape[1] == 133 and np.isfinite(a).all()
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-4)
