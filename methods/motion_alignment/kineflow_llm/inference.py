"""Standalone inference bundler and runner for KineFlow-LLM (1 LLM pass + K=4 flow steps).

Teacher-free, VQ-free, uses ONLY:
  - Pretrained Qwen3-0.6B-Base-en-zh-de base weights + compact LoRA/head adapter weights
  - Elastic Lexical-Duration Field (predicts sequence length + elastic semantic phase coordinates)
  - Lightweight 4-step ArticulatedKinematicFlowHead with optional closed-loop 3D FK feedback
  - Frozen A4 codec decoder + inverse LatentStandardizer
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
from .kinematic_flow import ArticulatedKinematicFlowHead
from .qwen_backbone import DEFAULT_QWEN_PATH, Qwen3BidirectionalSignBackbone, Qwen3TokenizerAdapter


def pack_kineflow_checkpoint(
    a4_model_pt: str | Path,
    kineflow_ckpt_pt: str | Path,
    out_pt: str | Path,
    *,
    qwen_path: str | Path = DEFAULT_QWEN_PATH,
    steps: int = 4,
    sigma_body: float = 0.40,
    sigma_hand: float = 0.70,
    vel_scale: float = 1.0,
    use_feedback: bool = True,
    use_elastic_duration: bool = True,
    mode: str = "flow",
) -> Path:
    """Pack a compact self-contained KineFlow-LLM inference bundle (LoRA + heads + A4 decoder)."""
    a4 = torch.load(a4_model_pt, map_location="cpu", weights_only=True, mmap=True)
    kf = torch.load(kineflow_ckpt_pt, map_location="cpu", weights_only=True)
    if a4["standardizer_meta"] != kf["stats"]:
        raise ValueError("KineFlow checkpoint stats do not match A4 standardizer metadata")

    hp = a4["hparams"]
    if kf.get("decoder") is not None:
        dec_weights = {k: v for k, v in kf["decoder"].items() if k.startswith(("dec_", "readout"))}
    else:
        dec_weights = {k: v for k, v in a4["codec"].items() if k.startswith(("dec_", "readout"))}
    payload = {
        "version": 1,
        "kind": "kineflow_llm",
        "qwen_path": str(qwen_path),
        "decoder": dec_weights,
        "scale": a4["standardizer"],
        "standardizer_meta": a4["standardizer_meta"],
        "codec_cfg": hp["codec"],
        "kineflow": kf,
        "inference": {
            "steps": int(steps),
            "sigma_body": float(sigma_body),
            "sigma_hand": float(sigma_hand),
            "vel_scale": float(vel_scale),
            "use_feedback": bool(use_feedback),
            "use_elastic_duration": bool(use_elastic_duration),
            "mode": str(mode),
        },
    }
    return atomic_torch_save(payload, out_pt)


class KineFlowSigner:
    """Standalone VQ-free 1-pass-LLM + K-step-Kinematic-Flow generator for 3D SLP."""

    def __init__(
        self,
        bundle_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        qwen_path_override: str | Path | None = None,
    ):
        self.device = torch.device(device)
        state = torch.load(bundle_path, map_location="cpu", weights_only=True)
        if state.get("kind") != "kineflow_llm" or state.get("version") != 1:
            raise ValueError(f"Unsupported KineFlowSigner bundle: {bundle_path}")

        qpath = Path(qwen_path_override or state["qwen_path"])
        self.tok = Qwen3TokenizerAdapter(qpath)

        kf = state["kineflow"]
        arch = kf["arch"]
        base_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.backbone = Qwen3BidirectionalSignBackbone(
            qpath,
            lora_r=int(arch["lora_r"]),
            lora_alpha=float(arch["lora_alpha"]),
            lora_dropout=0.0,
            trans_width=int(arch.get("trans_width", 384)),
            trans_heads=int(arch.get("trans_heads", 8)),
            trans_layers=int(arch.get("trans_layers", 6)),
            trans_dropout=0.0,
            latent_dim=int(arch.get("latent_dim", 96)),
            gradient_checkpointing=False,
            base_dtype=base_dtype,
        )
        self.backbone.load_trainable_state_dict(kf["backbone"])
        self.backbone.to(self.device).eval()

        self.flow_head: ArticulatedKinematicFlowHead | None = None
        if kf.get("flow_head") is not None:
            self.flow_head = ArticulatedKinematicFlowHead(**kf["flow_arch"]).to(self.device).eval()
            self.flow_head.load_state_dict(kf["flow_head"], strict=True)

        self.codec = build_codec(state["codec_cfg"])
        missing, unexpected = self.codec.load_state_dict(state["decoder"], strict=False)
        if unexpected or any(k.startswith(("dec_", "readout")) for k in missing):
            raise ValueError("Incomplete decoder weights in KineFlowSigner bundle")
        self.codec.to(self.device).eval()

        self.scale = LatentStandardizer(dim=int(self.codec.latent_dim))  # type: ignore[arg-type]
        self.scale.load_state_dict(state["scale"], strict=True)
        self.scale.to(self.device)

        self.inf_cfg: dict[str, Any] = dict(state["inference"])
        self.seed = int(kf.get("seed", 0))
        self.fk: DifferentiableSMPLXFK | None = None
        if self.inf_cfg.get("use_feedback", True) and self.inf_cfg.get("mode", "flow") == "flow":
            self.fk = DifferentiableSMPLXFK().to(self.device).eval()

    @torch.no_grad()
    def generate(
        self,
        inputs: Sequence[dict[str, Any]],
        *,
        draw: int = 0,
        batch_size: int = 24,
        override_frames: Sequence[int] | None = None,
    ) -> list[np.ndarray]:
        if not inputs:
            return []
        stride = int(self.codec.stride)  # type: ignore[arg-type]
        inf = self.inf_cfg
        preds: list[np.ndarray] = []

        for start in range(0, len(inputs), batch_size):
            chunk = inputs[start : start + batch_size]
            texts = [str(it.get("text", "")) for it in chunk]
            langs = torch.tensor(
                [lang_to_id(it.get("lang"), it.get("src")) for it in chunk],
                dtype=torch.long,
                device=self.device,
            )
            ids, tmask = self.tok.encode_batch(texts, device=self.device)

            # Single native-text bidirectional Qwen3 pass -> H_text + duration + elastic phase psi
            h_text, _ = self.backbone.encode_text_duration(ids, tmask, langs)
            pred_frames, psi = self.backbone.duration_field.predict_frames(h_text, tmask, langs, stride=stride)
            if override_frames is not None:
                frames = torch.tensor(
                    [max(4, (int(f) // (2 * stride)) * (2 * stride)) for f in override_frames[start : start + len(chunk)]],
                    dtype=torch.long,
                    device=self.device,
                )
            else:
                frames = pred_frames
            tok_lens = (frames // stride).clamp_min(2)
            mmask = torch.arange(int(tok_lens.max()), device=self.device)[None] < tok_lens[:, None]

            # Deep Elastic-Phase Monotonic Cross-Attention Transducer -> Z_LLM + mu_anchor
            phase_arg = psi if inf.get("use_elastic_duration", True) else None
            st = self.backbone.decode_states_from_text(h_text, tmask, langs, mmask, text_phase=phase_arg)
            z_llm = st["z_llm"]
            mu_anchor = st["mu_anchor"]

            if inf.get("mode", "flow") == "anchor" or self.flow_head is None:
                y = mu_anchor
            else:
                noises = []
                for it, ln in zip(chunk, tok_lens.tolist(), strict=True):
                    cid = f"{it.get('src', 'phoenix')}:{it['name']}"
                    gen = torch.Generator().manual_seed(stable_sample_seed(cid, self.seed, draw))
                    noises.append(torch.randn(ln, self.backbone.latent_dim, generator=gen))
                noise = pad_sequence(noises, batch_first=True).to(self.device)
                y = self.flow_head.sample_rollout(
                    z_llm,
                    mu_anchor,
                    mmask,
                    noise=noise,
                    steps=int(inf.get("steps", 4)),
                    sigma_body=float(inf.get("sigma_body", self.flow_head.sigma_body)),
                    sigma_hand=float(inf.get("sigma_hand", self.flow_head.sigma_hand)),
                    vel_scale=float(inf.get("vel_scale", 1.0)),
                    codec=self.codec,
                    scale=self.scale,
                    fk=self.fk,
                    use_feedback=bool(inf.get("use_feedback", True)),
                    detach_feedback=True,
                )

            poses = self.codec.decode(self.scale.inverse(y, mmask), mmask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(np.ascontiguousarray(row[:nf], dtype=np.float32))
        return preds
