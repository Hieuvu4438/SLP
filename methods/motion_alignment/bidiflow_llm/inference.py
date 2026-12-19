"""Standalone single-backbone inference bundler & runner for Method 10: BiDiFlow-LLM.

Unified 28-layer Bidirectional Qwen3-0.6B Continuous Flow Matching + Smooth GP Prior + Frozen
Lossless Continuous Codec Decoder (zero VQ quantization, zero external text encoder, 4 ODE steps).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ..a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from ..core.codec import build_codec
from ..core.data import lang_to_id
from ..core.geometry import DifferentiableSMPLXFK
from ..core.optim import atomic_torch_save
from ..kineflow_llm.kinematic_flow import extract_proprioceptive_3d
from ..kineflow_llm.qwen_backbone import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from .model import (
    PATCH_DIM,
    BiDiFlowLLM,
    pack_stride4_patches,
    sample_smooth_gp_noise,
    unpack_stride4_patches,
)


def make_geo_feedback_fn(codec, scale: LatentStandardizer, fk: DifferentiableSMPLXFK, mmask: torch.Tensor):
    """Build MoGeFi-style closed-loop 3D Proprioceptive Geometric Feedback extractor [B, M, 300] from x1 patches."""
    sl = int(mmask.shape[1])

    @torch.no_grad()
    def _geo_fn(x1_patches: torch.Tensor) -> torch.Tensor:
        y_hat = unpack_stride4_patches(x1_patches.float(), sl) * mmask.float().unsqueeze(-1)
        pose_s = codec.decode(scale.inverse(y_hat, mmask), mmask).float()[:, 0::2]
        bsz = pose_s.shape[0]
        j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
        prop = extract_proprioceptive_3d(
            j76.view(bsz, sl, 76, 3),
            lh21.view(bsz, sl, 21, 3),
            rh21.view(bsz, sl, 21, 3),
            mmask,
        )  # [B, sl, 150]
        geo_patches, _, _ = pack_stride4_patches(prop, mmask)  # [B, M, 300]
        return geo_patches

    return _geo_fn


def pack_bidiflow_checkpoint(
    uni_codec_pt: str | Path,
    bidiflow_ckpt_pt: str | Path,
    out_pt: str | Path,
    *,
    qwen_path: str | Path = DEFAULT_QWEN_PATH,
    steps: int = 4,
    cfg_scale: float = 1.0,
    cfg_interval: tuple[float, float] = (0.10, 0.90),
) -> Path:
    """Pack standalone BiDiFlow-LLM inference bundle (decoder + standardizer + LoRA/heads)."""
    uc = torch.load(uni_codec_pt, map_location="cpu", weights_only=True)
    bf = torch.load(bidiflow_ckpt_pt, map_location="cpu", weights_only=True)
    if uc["standardizer_meta"] != bf["stats"]:
        raise ValueError("BiDiFlow-LLM checkpoint stats do not match unified codec standardizer metadata")

    dec_weights = {k: v for k, v in uc["codec"].items() if k.startswith(("dec_", "readout"))}
    payload = {
        "version": 1,
        "kind": "bidiflow_llm",
        "qwen_path": str(qwen_path),
        "decoder": dec_weights,
        "scale": uc["standardizer"],
        "standardizer_meta": uc["standardizer_meta"],
        "codec_cfg": uc["codec_cfg"],
        "bidiflow": bf,
        "inference": {
            "steps": int(steps),
            "cfg_scale": float(cfg_scale),
            "cfg_interval": [float(cfg_interval[0]), float(cfg_interval[1])],
        },
    }
    return atomic_torch_save(payload, out_pt)


class BiDiFlowSigner:
    """Standalone 28-layer Bidirectional Qwen3-0.6B Smooth-GP Continuous Flow Signer."""

    def __init__(self, bundle_path: str | Path, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        state = torch.load(bundle_path, map_location="cpu", weights_only=True)
        if state.get("kind") != "bidiflow_llm":
            raise ValueError(f"Expected kind='bidiflow_llm', got {state.get('kind')!r}")

        self.inf_cfg = dict(state["inference"])
        self.qwen_path = state.get("qwen_path", str(DEFAULT_QWEN_PATH))
        self.tok = Qwen3TokenizerAdapter(self.qwen_path, max_length=128)

        self.codec = build_codec(state["codec_cfg"]).to(self.device).eval()
        missing, unexpected = self.codec.load_state_dict(state["decoder"], strict=False)
        bad_missing = [k for k in missing if k.startswith(("dec_", "readout"))]
        if unexpected or bad_missing:
            raise ValueError(f"Decoder mismatch: unexpected={unexpected}, missing={bad_missing}")
        self.codec.requires_grad_(False)

        self.scale = LatentStandardizer(dim=int(self.codec.latent_dim)).to(self.device).eval()
        self.scale.load_state_dict(state["scale"], strict=True)

        bf = state["bidiflow"]
        self.model = BiDiFlowLLM(self.qwen_path, **bf["model_cfg"]).to(self.device).eval()
        self.model.load_trainable_state_dict(bf["model"])
        self.model.requires_grad_(False)
        self.fk = DifferentiableSMPLXFK().to(self.device).eval() if self.model.use_geo_feedback else None

    @torch.no_grad()
    def generate(
        self,
        items: Sequence[dict[str, Any]],
        *,
        draw: int = 0,
        batch_size: int = 32,
        steps: int | None = None,
        cfg_scale: float | None = None,
    ) -> list[np.ndarray]:
        """Generate SMPL-X 133-D pose sequences [T_i, 133] for a list of SOKE dataset items."""
        ode_steps = int(self.inf_cfg["steps"] if steps is None else steps)
        w_cfg = float(self.inf_cfg["cfg_scale"] if cfg_scale is None else cfg_scale)
        lo_t, hi_t = self.inf_cfg.get("cfg_interval", [0.10, 0.90])
        preds: list[np.ndarray] = []

        for st in range(0, len(items), batch_size):
            batch = items[st : st + batch_size]
            texts = [str(it["text"]) for it in batch]
            tids, tmask = self.tok.encode_batch(texts, device=self.device)
            lang_ids = torch.tensor(
                [lang_to_id(str(it.get("src", "csl"))) for it in batch],
                dtype=torch.long,
                device=self.device,
            )

            dur = self.model.predict_duration(tids, tmask, lang_ids)
            units = torch.round(dur["total_dur"] / 2.0).long().clamp(8, 110)
            frames = units * 4
            tok_lens = (frames // 2).clamp_min(4)
            patch_lens = (tok_lens + 1) // 2

            pmask = torch.arange(int(patch_lens.max()), device=self.device)[None] < patch_lens[:, None]
            mmask = torch.arange(int(tok_lens.max()), device=self.device)[None] < tok_lens[:, None]

            noises = []
            for it, pln in zip(batch, patch_lens.tolist(), strict=True):
                src = str(it.get("src", "csl"))
                name = str(it.get("name", it.get("text", "")))
                gen = torch.Generator(device=self.device).manual_seed(
                    stable_sample_seed(f"{src}:{name}", 0, int(draw))
                )
                noises.append(
                    sample_smooth_gp_noise(
                        (1, pln, PATCH_DIM),
                        device=self.device,
                        ell=self.model.gp_ell,
                        generator=gen,
                    )[0]
                )
            noise = pad_sequence(noises, batch_first=True).to(self.device)

            geo_fn = make_geo_feedback_fn(self.codec, self.scale, self.fk, mmask) if self.fk is not None else None
            p_gen = self.model.sample(
                tids,
                tmask,
                lang_ids,
                pmask,
                steps=ode_steps,
                cfg_scale=w_cfg,
                cfg_interval=(float(lo_t), float(hi_t)),
                noise=noise,
                geo_fn=geo_fn,
            )
            y_gen = unpack_stride4_patches(p_gen, int(tok_lens.max())) * mmask.float().unsqueeze(-1)
            poses = self.codec.decode(self.scale.inverse(y_gen, mmask), mmask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(row[:nf].copy())
        return preds
