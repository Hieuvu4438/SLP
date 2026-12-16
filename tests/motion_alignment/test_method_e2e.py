"""End-to-end integration tests for Method(BaseMethod), save/load, teacher-free inference, and CLI."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys

import numpy as np
import torch

from methods.motion_alignment.data import POSE_DIM
from methods.motion_alignment.method import Method
from methods.motion_alignment.training import apply_experiment_preset
from slp import config as config_lib
from slp.data.base import Split
from slp.registry import get_method
from slp.tracking.run import RunContext


def _make_splits():
    rng = np.random.default_rng(7)
    tr_in = [
        {"name": f"tr_{i}", "text": f"train sentence {i}", "src": "phoenix", "lang": "de_DGS"}
        for i in range(6)
    ]
    tr_tg = [rng.standard_normal((16 if i % 2 == 0 else 24, POSE_DIM)).astype(np.float32) * 0.2 for i in range(6)]
    va_in = [
        {"name": f"va_{i}", "text": f"val sentence {i}", "src": "phoenix", "lang": "de_DGS"}
        for i in range(4)
    ]
    va_tg = [rng.standard_normal((20, POSE_DIM)).astype(np.float32) * 0.2 for i in range(4)]
    return (
        Split(tr_in, tr_tg, meta={"source": "phoenix", "split": "train"}),
        Split(va_in, va_tg, meta={"source": "phoenix", "split": "val"}),
    )


def _smoke_cfg(preset: str = "A0", *, device: str = "cpu") -> dict:
    base = config_lib.compose("motion_alignment", "phoenix_smplx")
    cfg = apply_experiment_preset(base, preset, budget="smoke")
    hp = cfg["method"]
    hp["device"] = device
    hp["precision"] = "fp32"
    hp["text"]["backend"] = "bytes"
    hp["text"]["byte_dim"] = 32
    hp["codec"]["loss"]["fk_enabled"] = False
    hp["codec"]["encoder"]["width"] = 32
    hp["codec"]["encoder"]["heads"] = 4
    hp["codec"]["decoder"]["width"] = 32
    hp["codec"]["decoder"]["heads"] = 4
    hp["codec"]["decoder"]["blocks"] = 2
    hp["codec"]["decoder"]["head_width"] = 32
    hp["codec"]["z_dims"] = [8, 8, 8, 8]
    hp["duration"]["hidden"] = 32
    hp["duration"]["lang_dim"] = 8
    hp["flow"]["width"] = 32
    hp["flow"]["heads"] = 4
    hp["flow"]["blocks"] = 2
    hp["sample"]["steps"] = 3
    return cfg


def test_registry_and_method_fit_save_load_predict_without_teachers_or_poses(tmp_path):
    cls = get_method("motion_alignment")
    assert cls is Method

    train_sp, val_sp = _make_splits()
    cfg = _smoke_cfg("A0", device="cpu")
    ctx = RunContext(run_dir=tmp_path / "run1", seed=3, logger=logging.getLogger("test_ma"))
    ctx.run_dir.mkdir(parents=True, exist_ok=True)

    method = Method(cfg, ctx)
    method.fit(train_sp, val_sp)
    method.save()
    assert (ctx.ckpt_dir / "model.pt").is_file()

    # Text-only inputs (NO poses, NO teacher cache!)
    text_only_inputs = [
        {"name": "eval_0", "text": "guten tag welt", "src": "phoenix", "lang": "de_DGS"},
        {"name": "eval_1", "text": "hello sign world", "src": "how2sign", "lang": "en_ASL"},
    ]
    preds_before = method.predict(text_only_inputs)
    assert len(preds_before) == 2
    for arr in preds_before:
        assert arr.ndim == 2 and arr.shape[1] == POSE_DIM
        assert 40 <= arr.shape[0] <= 400 and arr.shape[0] % 4 == 0
        assert np.isfinite(arr).all()

    # Copy ONLY model.pt into a clean directory (no poses, no teacher files) and reload
    isolated_dir = tmp_path / "isolated_infer"
    isolated_dir.mkdir()
    shutil.copy2(ctx.ckpt_dir / "model.pt", isolated_dir / "model.pt")

    ctx2 = RunContext(run_dir=tmp_path / "run2", seed=3, logger=logging.getLogger("test_ma2"))
    ctx2.run_dir.mkdir(parents=True, exist_ok=True)
    method2 = Method(cfg, ctx2)
    method2.load(isolated_dir)
    preds_after = method2.predict(text_only_inputs)

    for a, b in zip(preds_before, preds_after, strict=True):
        assert a.shape == b.shape
        assert np.allclose(a, b, atol=1e-6), "Reloaded model must match pre-save predictions exactly"

    # Multi-sample draws produce distinct valid samples across sample_idx
    multi = method2.predict_multi(text_only_inputs, num_samples=2)
    assert len(multi) == 2 and len(multi[0]) == 2
    assert multi[0][0].shape == multi[0][1].shape
    assert np.allclose(multi[0][0], preds_after[0], atol=1e-6)


def test_direct_133d_flow_end_to_end(tmp_path):
    train_sp, val_sp = _make_splits()
    cfg = _smoke_cfg("D_direct", device="cpu")
    ctx = RunContext(run_dir=tmp_path / "run_direct", seed=0, logger=logging.getLogger("test_direct"))
    ctx.run_dir.mkdir(parents=True, exist_ok=True)

    method = Method(cfg, ctx)
    method.fit(train_sp, val_sp)
    preds = method.predict(val_sp.inputs[:2])
    assert len(preds) == 2
    for arr in preds:
        assert arr.ndim == 2 and arr.shape[1] == POSE_DIM
        assert np.isfinite(arr).all()


def test_cli_presets_command():
    proc = subprocess.run(
        [sys.executable, "-m", "methods.motion_alignment", "presets"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "A4" in proc.stdout
    assert "F2_repa_e" in proc.stdout
