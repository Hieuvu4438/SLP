"""Unit tests for Method 9: AutoPropFlow (Continuous AR Qwen3 + 3D Proprioceptive Chunk Flow)."""

from __future__ import annotations

import torch

from methods.motion_alignment.a4_latent_flow import LatentStandardizer
from methods.motion_alignment.autopropflow import CHUNK_SIZE, AutoPropFlowModel, chunk_sequence
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.kineflow_llm.kinematic_flow import PROPRIO_3D_DIM


class _StubFK(torch.nn.Module):
    def forward_sparse(self, poses: torch.Tensor, chunk: int = 1024):
        dev = poses.device
        w = torch.linspace(0.01, 0.05, 133, device=dev, dtype=poses.dtype)
        base = (poses * w).sum(dim=-1, keepdim=True)
        j76 = (torch.linspace(0.0, 0.25, 76, device=dev)[None, :, None] * base[:, None]).expand(-1, 76, 3).clone()
        lh21 = (torch.linspace(0.0, 0.05, 21, device=dev)[None, :, None] * base[:, None]).expand(-1, 21, 3).clone()
        rh21 = lh21.clone()
        lh21[:, 5, 0] = 0.08
        lh21[:, 17, 1] = 0.06
        rh21[:, 5, 0] = 0.08
        rh21[:, 17, 1] = 0.06
        return j76, lh21, rh21


def test_autopropflow_chunking_teacher_forcing_padding_invariance_and_kv_gen():
    torch.manual_seed(0)
    tiny_qcfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }
    model = AutoPropFlowModel(
        None,
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        chunk_size=CHUNK_SIZE,
        flow_width=64,
        flow_depth=2,
        qwen_config_override=tiny_qcfg,
    ).eval()

    y = torch.randn(2, 12, 96)
    proprio = torch.randn(2, 12, PROPRIO_3D_DIM)
    mmask = torch.tensor([[1] * 8 + [0] * 4, [1] * 12], dtype=torch.bool)
    ch = chunk_sequence(y, proprio, mmask, chunk_size=CHUNK_SIZE)
    assert ch["y_chunks"].shape == (2, 3, 4, 96)
    assert ch["eos_target"][0].tolist() == [0.0, 1.0, 0.0]
    assert ch["eos_target"][1].tolist() == [0.0, 0.0, 1.0]

    tids = torch.randint(1, 100, (2, 8))
    tmask = torch.tensor([[1] * 5 + [0] * 3, [1] * 8], dtype=torch.bool)
    lang = torch.tensor([0, 1])

    # Batch=2 vs Batch=1 must match identically (zero RoPE text-padding leakage!)
    out_b = model.forward_teacher_forced(tids, tmask, lang, ch["y_chunks"], ch["p_summary"], ch["chunk_mask"])
    out_0 = model.forward_teacher_forced(tids[:1, :5], tmask[:1, :5], lang[:1], ch["y_chunks"][:1, :2], ch["p_summary"][:1, :2], ch["chunk_mask"][:1, :2])
    assert torch.allclose(out_b["h_chunks"][0, :2], out_0["h_chunks"][0], atol=1e-4)

    # Compact trainable_state_dict roundtrip excludes frozen Qwen base weights
    sd = model.trainable_state_dict()
    assert not any(k.startswith("qwen.") and ".lora_" not in k for k in sd)
    model.load_trainable_state_dict(sd)

    # Exact KV-cached autoregressive chunk generation with AR-CFG & 3D proprioceptive loop
    codec = build_codec({"name": "part_vae", "stride": 2, "latent_dim": 96, "width": 64, "depth": 1}).eval()
    scale = LatentStandardizer(dim=96)
    fk = _StubFK()
    y_gen, n_ch = model.generate_chunks(
        tids[:1, :5], tmask[:1, :5], lang[:1],
        codec=codec, scale=scale, fk=fk,
        max_chunks=4, min_chunks=2, eos_threshold=0.99, steps_flow=4, cfg_scale=1.3, seed=42,
    )
    assert n_ch == 4 and y_gen.shape == (1, 16, 96) and torch.isfinite(y_gen).all()
