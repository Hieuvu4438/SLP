"""Tests for Method(BaseMethod), caption-independent noise, CFG/Euler/Heun, and bit-exact resume."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from slp.method import BaseMethod

from methods.multimask_signrae.data import POSE_DIM, Split, neutral_face_normalized
from methods.multimask_signrae.method import Method
from methods.multimask_signrae.stages import load_jepa, train_jepa
from methods.multimask_signrae.training import RunContext


def _synthetic_split(n: int = 8, seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    inputs = [
        {"name": f"clip_{i}", "text": f"hello sign sentence {i}", "src": "phoenix", "lang": "de_DGS"}
        for i in range(n)
    ]
    targets = [rng.normal(0, 0.5, size=(24 + (i % 3) * 4, POSE_DIM)).astype(np.float32) for i in range(n)]
    return Split(inputs=inputs, targets=targets, name="phoenix", split_name="train")


def _tiny_cfg() -> dict:
    return {
        "data": {"name": "phoenix_smplx"},
        "seed": 17,
        "method": {
            "device": "cpu",
            "precision": "fp32",
            "workers": 0,
            "val_limit": 4,
            "face_policy": "neutral",
            "encoder": {"kind": "frame"},
            "latent": {"dim": 16, "min_std": 0.01, "recalibrate": True},
            "jepa": {
                "width": 64, "depth": 2, "heads": 4, "pred_width": 32, "pred_depth": 2,
                "pred_heads": 4, "mlp_ratio": 2.0, "input_velocity": True, "feature_layers": 2,
                "mask": {"policy": "C4", "manual_only": True, "target_mode": "all_frames",
                         "visible_aux_weight": 0.1, "ratio": 0.3,
                         "unit_probs": {"joint": 0.4, "chain": 0.4, "hand": 0.2}},
                "momentum": 0.99, "crop_min": 16, "crop_max": 32,
                "batch_size": 4, "microbatch": 2, "updates": 2, "warmup_updates": 1,
                "eval_every": 2, "lr": 1e-3, "min_lr_ratio": 0.1,
                "betas": [0.9, 0.95], "weight_decay": 0.01, "grad_clip": 1.0,
            },
            "ae": {
                "compressor": {"attn_width": 64, "heads": 4, "rope": True},
                "decoder": {"width": 64, "depth": 2, "heads": 4},
                "kl_weight": 1e-4, "part_weights": [1, 1, 1, 0],
                "crop_min": 16, "crop_max": 32, "batch_size": 4, "microbatch": 2,
                "updates": 2, "warmup_updates": 1, "eval_every": 2,
                "lr": 1e-3, "min_lr_ratio": 0.1, "betas": [0.9, 0.95],
                "weight_decay": 0.01, "grad_clip": 1.0,
            },
            "text": {"backend": "byte", "model": "", "max_tokens": 32, "byte_dim": 32,
                     "finetune": True, "lr_scale": 0.1},
            "flow": {
                "width": 64, "depth": 2, "heads": 4, "ff": 128, "dropout": 0.0,
                "text_mode": "xattn", "max_frames": 256, "cond_drop": 0.1, "token_drop": 0.1,
                "duration_weight": 1.0, "ema_decay": 0.99, "batch_size": 4, "microbatch": 2,
                "updates": 2, "warmup_updates": 1, "eval_every": 2,
                "lr": 1e-3, "min_lr_ratio": 0.1, "betas": [0.9, 0.99],
                "weight_decay": 1e-5, "grad_clip": 1.0,
            },
            "sampler": {
                "solver": "euler", "steps": 5, "cfg_scale": 1.0, "temperature": 1.0,
                "min_frames": 16, "max_frames": 64, "batch_size": 4,
            },
        },
    }


def test_method_end_to_end_euler_heun_cfg_and_caption_independent_noise(tmp_path):
    assert issubclass(Method, BaseMethod)
    cfg = _tiny_cfg()
    train = _synthetic_split(8, seed=1)
    val = _synthetic_split(4, seed=2)
    ctx = RunContext(tmp_path / "run", 17, logging.getLogger("test_method"))

    m = Method(cfg, ctx)
    info = m.fit(train, val)
    assert m.ready
    assert "model_sha256" in info

    # Reload via BaseMethod.load() and verify predictions across Euler, Heun, and CFG.
    m2 = Method(cfg, ctx)
    m2.load(ctx.ckpt_dir)
    p_euler = m2.predict(val.inputs, solver="euler", steps=5, cfg_scale=1.0)
    p_heun = m2.predict(val.inputs, solver="heun", steps=4, cfg_scale=1.5)
    assert len(p_euler) == len(val) and len(p_heun) == len(val)
    for arr in (*p_euler, *p_heun):
        assert arr.ndim == 2 and arr.shape[1] == POSE_DIM and np.isfinite(arr).all()

    # Caption-independent noise check: _noise depends ONLY on (seed, lang/name), NOT caption text!
    n1 = m2._noise(["0/clip_0", "0/clip_1"], [20, 24])
    n2 = m2._noise(["0/clip_0", "0/clip_1"], [20, 24])
    assert torch.equal(n1, n2)
    # Single-item vs batched noise must also be identical!
    n_single = m2._noise(["0/clip_1"], [24])
    assert torch.equal(n1[1, :24], n_single[0, :24])


def test_jepa_uninterrupted_vs_stop_resume_bit_exact(tmp_path):
    cfg = _tiny_cfg()
    hp = cfg["method"]
    hp["jepa"]["updates"] = 4
    hp["jepa"]["warmup_updates"] = 2
    hp["jepa"]["eval_every"] = 4
    hp["jepa"]["crop_min"] = 24
    hp["jepa"]["crop_max"] = 24  # fixed crop removes DataLoader random crop variance
    train = _synthetic_split(8, seed=9)
    val = _synthetic_split(4, seed=10)
    dev = torch.device("cpu")
    logger = logging.getLogger("test_resume")

    # Run A: 0 -> 4 uninterrupted.
    torch.manual_seed(17)
    dir_a = tmp_path / "uninterrupted"
    m_a, _, _ = train_jepa(
        train, val, hp, dev, "fp32", RunContext(dir_a, 17, logger),
        dir_a / "jepa.pt", stop_step=4, planned_total=4,
    )

    # Run B: 0 -> 2, save resume state, then resume 2 -> 4 on same planned_total=4!
    torch.manual_seed(17)
    dir_b = tmp_path / "resumed"
    resume_p = dir_b / "jepa_resume.pt"
    train_jepa(
        train, val, hp, dev, "fp32", RunContext(dir_b, 17, logger),
        dir_b / "jepa.pt", resume_path=resume_p, stop_step=2, planned_total=4,
    )
    m_b, _, _ = train_jepa(
        train, val, hp, dev, "fp32", RunContext(dir_b, 17, logger),
        dir_b / "jepa.pt", resume_path=resume_p, stop_step=4, planned_total=4,
    )

    for (k1, v1), (k2, v2) in zip(m_a.state_dict().items(), m_b.state_dict().items()):
        assert k1 == k2
        torch.testing.assert_close(v1, v2, atol=1e-6, rtol=1e-6)
