"""Tests for R0/R0N/R1 & R2 LatentSpace, neutral face contract, Full-H, and v2 checkpoints."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from methods.multimask_signrae.autoencoder import (
    FullHDecoder,
    LatentSpace,
    autoencoder_losses,
    full_h_losses,
)
from methods.multimask_signrae.data import (
    MANUAL_DIM,
    POSE_DIM,
    neutral_face_normalized,
)
from methods.multimask_signrae.jepa import (
    JointTimeJEPA,
    SignJEPA,
    default_manual_graph_distances,
)
from methods.multimask_signrae.stages import load_jepa, load_space, save_jepa, save_space


def _r1_spec(face_policy: str = "neutral") -> dict:
    return {
        "kind": "jepa",
        "latent_dim": 16,
        "face_policy": face_policy,
        "encoder": {
            "width": 64, "depth": 2, "heads": 4, "mlp_ratio": 2.0,
            "input_velocity": True, "feature_layers": 2,
        },
        "compressor": {"attn_width": 64, "heads": 4, "rope": True},
        "decoder": {"width": 64, "depth": 2, "heads": 4},
        "adapter": None,
    }


def _r2_spec(adapter_mode: str = "part_attn") -> dict:
    return {
        "kind": "joint_time",
        "latent_dim": 16,
        "face_policy": "neutral",
        "encoder": {
            "patch": 2, "width": 48, "heads": 4, "local_blocks": 1, "global_blocks": 1,
            "local_window": 4, "relative_limit": 16, "mlp_ratio": 2.0, "dropout": 0.0,
        },
        "compressor": {"attn_width": 64, "heads": 4, "rope": True},
        "decoder": {"width": 64, "depth": 2, "heads": 4},
        "adapter": {"mode": adapter_mode, "out_dim": 64},
    }


def test_r1_neutral_face_exact_raw_zero_and_frozen_teacher():
    torch.manual_seed(0)
    mean = np.random.default_rng(0).normal(0, 0.2, POSE_DIM).astype(np.float32)
    std = np.random.default_rng(1).uniform(0.05, 0.5, POSE_DIM).astype(np.float32)
    nf = neutral_face_normalized(mean, std)

    space = LatentSpace(**_r1_spec("neutral"))
    space.set_neutral_face(torch.from_numpy(nf))
    poses = torch.randn(2, 25, POSE_DIM)
    lengths = torch.tensor([19, 25])

    out = autoencoder_losses(space, poses, lengths, {"part_weights": [1, 1, 1, 0], "kl_weight": 1e-4})
    assert "mse_face" not in out
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # Teacher stays strictly frozen; compressor & decoder get gradients.
    assert space.encoder is not None
    for p in space.encoder.parameters():
        assert p.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in space.compressor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in space.decoder.parameters())

    # Decoded face channels MUST denormalize to exact raw 0.0!
    space.eval()
    with torch.no_grad():
        mu, _ = space.posterior(poses, lengths)
        dec = space.decode(mu, lengths)
    raw = dec[0, :19].numpy() * (std + 1e-10) + mean
    assert np.max(np.abs(raw[:, MANUAL_DIM:])) < 1e-5


@pytest.mark.parametrize("adapter_mode", ["part_attn", "mean_repeat"])
def test_r2_joint_time_provider_gradients_and_odd_length(adapter_mode: str):
    torch.manual_seed(1)
    spec = _r2_spec(adapter_mode)
    space = LatentSpace(**spec)
    jepa = JointTimeJEPA(
        distances=default_manual_graph_distances(),
        patch=2, width=48, heads=4, local_blocks=1, global_blocks=1,
        local_window=4, relative_limit=16, mlp_ratio=2.0, dropout=0.0,
        pred_width=48, pred_depth=2, pred_heads=4,
    )
    space.load_teacher(jepa)
    poses = torch.randn(2, 21, POSE_DIM)  # odd length 21!
    lengths = torch.tensor([15, 21])

    out = autoencoder_losses(space, poses, lengths, {"part_weights": [1, 1, 1, 0], "kl_weight": 1e-4})
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    assert space.provider is not None
    # Frozen JointTimeEncoder must have ZERO gradients, while adapter receives gradients!
    for p in space.provider.encoder.parameters():
        assert p.grad is None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in space.provider.adapter.parameters()
    )


def test_full_h_decoder_and_v2_checkpoint_fail_closed(tmp_path):
    torch.manual_seed(2)
    spec = _r1_spec("neutral")
    space = LatentSpace(**spec)
    poses = torch.randn(2, 20, POSE_DIM)
    lengths = torch.tensor([16, 20])
    fh = FullHDecoder(in_dim=64, width=64, depth=2, heads=4, manual_only=True)
    feats = space.features(poses, lengths)
    loss_d = full_h_losses(fh, feats, poses, lengths)
    assert torch.isfinite(loss_d["loss"])
    loss_d["loss"].backward()

    # Checkpoint v2 save/load round-trip and fail-closed checks.
    ae_path = tmp_path / "ae.pt"
    save_space(space, spec, ae_path)
    with pytest.raises(ValueError, match="no latent calibration"):
        load_space(ae_path, torch.device("cpu"), need_calibration=True)

    save_space(space, spec, ae_path, extra={"calibration": {"clips": 2}})
    loaded, loaded_spec, _ = load_space(ae_path, torch.device("cpu"), need_calibration=True)
    assert loaded_spec == spec
    for (k1, v1), (k2, v2) in zip(space.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    # JEPA v2 round-trip.
    arch = dict(
        width=64, depth=2, heads=4, pred_width=32, pred_depth=2, pred_heads=4,
        mlp_ratio=2.0, input_velocity=True, feature_layers=2,
        manual_only=True, target_mode="all_frames", visible_aux_weight=0.1,
    )
    j = SignJEPA(**arch)
    jp = tmp_path / "jepa.pt"
    save_jepa(j, arch, jp, encoder_kind="frame", meta={"mask_policy": "C4", "step": 10})
    jl, al, ml = load_jepa(jp, torch.device("cpu"))
    assert al == arch and ml["mask_policy"] == "C4" and ml["step"] == 10
    assert torch.equal(j.mask_value, jl.mask_value)
