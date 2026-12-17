"""Unit tests for Method 6: PropFlow-Sign (padding invariance, rollout, bundle roundtrip)."""

from __future__ import annotations

import copy

import numpy as np
import torch

from methods.motion_alignment.a4_latent_flow import LatentStandardizer
from methods.motion_alignment.core.codec import DurationPredictor, build_codec
from methods.motion_alignment.kineflow_llm import articulated_self_flow_loss
from methods.motion_alignment.propflow_sign import (
    PropFlowSigner,
    PropFlowTransducer,
    build_propflow_flow_head,
    pack_propflow_checkpoint,
)


def test_propflow_transducer_padding_invariance_and_rollout_grads():
    torch.manual_seed(0)
    tr = PropFlowTransducer(
        text_dim=32, width=48, heads=4, layers=2, text_layers=1, dropout=0.0, text_token_drop=0.0
    ).eval()
    fl = build_propflow_flow_head(width=48, heads=4, layers=2, dropout=0.0, sigma_body=0.28, sigma_hand=0.55)
    ema_fl = copy.deepcopy(fl).eval()

    txt = torch.randn(2, 7, 32)
    tmask = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    lang = torch.tensor([0, 1])
    mmask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    with torch.no_grad():
        st_b = tr(txt, tmask, lang, mmask)
        st_s = tr(txt[:1, :4], tmask[:1, :4], lang[:1], mmask[:1, :5])
    assert (st_b["z_kin"][0, :5] - st_s["z_kin"][0]).abs().max().item() < 5e-4
    assert (st_b["mu_anchor"][0, :5] - st_s["mu_anchor"][0]).abs().max().item() < 5e-4
    assert abs(st_b["dur_out"]["total_dur"][0].item() - st_s["dur_out"]["total_dur"][0].item()) < 5e-4

    tr.train()
    fl.train()
    st = tr(txt, tmask, lang, mmask)
    y_gt = torch.randn(2, 7, 96) * mmask.float().unsqueeze(-1)
    sf = articulated_self_flow_loss(fl, ema_fl, y_gt, st["z_kin"], st["mu_anchor"], mmask, p_asym=0.5, rep_weight=0.1)
    y_roll = fl.sample_rollout(st["z_kin"], st["mu_anchor"], mmask, steps=4, use_feedback=False)
    loss = sf["total"] + (y_roll - y_gt).square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tr.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in fl.parameters())


def test_propflow_pack_and_signer_roundtrip(tmp_path):
    torch.manual_seed(5)
    codec_cfg = {"name": "part_vae", "stride": 2, "latent_dim": 96, "width": 64, "depth": 1}
    codec = build_codec(codec_cfg)
    scale = LatentStandardizer(dim=96)
    dur_cfg = {"hidden": 32, "min_units": 4, "max_units": 16}
    dur = DurationPredictor(32, **dur_cfg)
    meta = {"dummy": "pf1"}
    a4_pt = tmp_path / "a4.pt"
    torch.save(
        {
            "codec": codec.state_dict(),
            "standardizer": scale.state_dict(),
            "standardizer_meta": meta,
            "duration": dur.state_dict(),
            "hparams": {
                "text": {"backend": "bytes", "byte_dim": 32, "max_tokens": 32},
                "duration": dur_cfg,
                "codec": codec_cfg,
            },
        },
        a4_pt,
    )

    arch = {
        "text_dim": 32,
        "width": 48,
        "heads": 4,
        "layers": 1,
        "text_layers": 1,
        "dropout": 0.0,
        "text_token_drop": 0.0,
    }
    flow_arch = {"llm_dim": 48, "latent_dim": 96, "width": 48, "heads": 4, "layers": 1, "dropout": 0.0}
    tr = PropFlowTransducer(**arch).eval()
    fl = build_propflow_flow_head(width=48, heads=4, layers=1, dropout=0.0).eval()
    dec_sd = {k: v for k, v in codec.state_dict().items() if k.startswith(("dec_", "readout"))}

    pf_pt = tmp_path / "propflow.pt"
    torch.save(
        {
            "transducer": tr.state_dict(),
            "flow_head": fl.state_dict(),
            "decoder": dec_sd,
            "arch": arch,
            "flow_arch": flow_arch,
            "stats": meta,
            "seed": 0,
        },
        pf_pt,
    )

    bundle_pt = tmp_path / "propflow_bundle.pt"
    pack_propflow_checkpoint(a4_pt, pf_pt, bundle_pt, steps=4, use_feedback=False, use_elastic_duration=True)
    signer = PropFlowSigner(bundle_pt, device="cpu")
    items = [
        {"name": "clip_a", "text": "hello sign", "src": "phoenix", "lang": "de_DGS"},
        {"name": "clip_b", "text": "weather rain tomorrow", "src": "phoenix", "lang": "de_DGS"},
    ]
    out1 = signer.generate(items, draw=0, batch_size=2)
    out2 = signer.generate(items, draw=0, batch_size=1)
    assert len(out1) == 2
    for a, b in zip(out1, out2, strict=True):
        assert a.ndim == 2 and a.shape[1] == 133 and np.isfinite(a).all()
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-4)
