"""Standalone inference bundler & runner for Method 6: PropFlow-Sign (~14M params, 4 ODE steps).

Uses ONLY frozen mBART encoder, PropFlowTransducer (+ Elastic Lexical-Duration or A4 Duration),
4-step ArticulatedKinematicFlowHead with Closed-Loop 3D Proprioceptive Geometric Feedback,
inverse LatentStandardizer, and continuous (optionally co-adapted) A4 decoder — ZERO VQ, ZERO teachers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ..a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from ..core.codec import DurationPredictor, build_codec
from ..core.data import FrozenTextEncoder, lang_to_id, masked_text_mean
from ..core.geometry import DifferentiableSMPLXFK
from ..core.optim import atomic_torch_save
from ..kineflow_llm.kinematic_flow import ArticulatedKinematicFlowHead
from .model import PropFlowTransducer


def pack_propflow_checkpoint(
    a4_model_pt: str | Path,
    propflow_ckpt_pt: str | Path,
    out_pt: str | Path,
    *,
    steps: int = 4,
    sigma_body: float = 0.28,
    sigma_hand: float = 0.55,
    vel_scale: float = 1.0,
    use_feedback: bool = True,
    use_elastic_duration: bool = True,
    use_elastic_phase: bool = True,
    mode: str = "flow",
) -> Path:
    """Pack a self-contained VQ-free, teacher-free PropFlow-Sign checkpoint."""
    a4 = torch.load(a4_model_pt, map_location="cpu", weights_only=True, mmap=True)
    pf = torch.load(propflow_ckpt_pt, map_location="cpu", weights_only=True)
    if a4["standardizer_meta"] != pf["stats"]:
        raise ValueError("PropFlow checkpoint stats do not match A4 standardizer metadata")

    hp = a4["hparams"]
    if pf.get("decoder") is not None:
        dec_weights = {k: v for k, v in pf["decoder"].items() if k.startswith(("dec_", "readout"))}
    else:
        dec_weights = {k: v for k, v in a4["codec"].items() if k.startswith(("dec_", "readout"))}

    payload = {
        "version": 1,
        "kind": "propflow_sign",
        "decoder": dec_weights,
        "scale": a4["standardizer"],
        "standardizer_meta": a4["standardizer_meta"],
        "duration": a4["duration"],
        "text": hp["text"],
        "duration_cfg": hp["duration"],
        "codec_cfg": hp["codec"],
        "propflow": pf,
        "inference": {
            "steps": int(steps),
            "sigma_body": float(sigma_body),
            "sigma_hand": float(sigma_hand),
            "vel_scale": float(vel_scale),
            "use_feedback": bool(use_feedback),
            "use_elastic_duration": bool(use_elastic_duration),
            "use_elastic_phase": bool(use_elastic_phase),
            "mode": str(mode),
        },
    }
    return atomic_torch_save(payload, out_pt)


class PropFlowSigner:
    """Standalone VQ-free 4-step Proprioceptive 3D-Feedback Sign Language generator."""

    def __init__(self, bundle_path: str | Path, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        state = torch.load(bundle_path, map_location="cpu", weights_only=True)
        if state.get("kind") != "propflow_sign" or state.get("version") != 1:
            raise ValueError(f"Unsupported PropFlowSigner bundle: {bundle_path}")

        tc = state["text"]
        self.text = FrozenTextEncoder(
            backend=tc["backend"],
            pretrained=tc.get("pretrained", "facebook/mbart-large-cc25"),
            revision=tc.get("revision"),
            max_tokens=int(tc.get("max_tokens", 288)),
            byte_dim=int(tc.get("byte_dim", 128)),
            languages=tuple(tc.get("languages", ("de_DE", "zh_CN", "en_XX"))),
        ).to(self.device).eval()

        dc = {k: v for k, v in state["duration_cfg"].items() if k != "train"}
        self.a4_duration = DurationPredictor(self.text.output_dim, **dc)
        self.a4_duration.load_state_dict(state["duration"], strict=True)
        self.a4_duration.to(self.device).eval()

        self.codec = build_codec(state["codec_cfg"])
        missing, unexpected = self.codec.load_state_dict(state["decoder"], strict=False)
        if unexpected or any(k.startswith(("dec_", "readout")) for k in missing):
            raise ValueError("Incomplete decoder weights in PropFlowSigner bundle")
        self.codec.to(self.device).eval()

        self.scale = LatentStandardizer(dim=int(self.codec.latent_dim))  # type: ignore[arg-type]
        self.scale.load_state_dict(state["scale"], strict=True)
        self.scale.to(self.device)

        pf = state["propflow"]
        self.transducer = PropFlowTransducer(**pf["arch"]).to(self.device).eval()
        self.transducer.load_state_dict(pf["transducer"], strict=True)

        self.flow_head: ArticulatedKinematicFlowHead | None = None
        if pf.get("flow_head") is not None:
            self.flow_head = ArticulatedKinematicFlowHead(**pf["flow_arch"]).to(self.device).eval()
            self.flow_head.load_state_dict(pf["flow_head"], strict=True)

        self.seed = int(pf.get("seed", 0))
        self.inf_cfg: dict[str, Any] = dict(state["inference"])
        self.fk: DifferentiableSMPLXFK | None = None
        if self.inf_cfg.get("use_feedback", True) and self.inf_cfg.get("mode", "flow") == "flow":
            self.fk = DifferentiableSMPLXFK().to(self.device).eval()

    @torch.no_grad()
    def generate(
        self,
        inputs: Sequence[dict[str, Any]],
        *,
        draw: int = 0,
        batch_size: int = 32,
        override_frames: Sequence[int] | None = None,
    ) -> list[np.ndarray]:
        if not inputs:
            return []
        stride = int(self.codec.stride)  # type: ignore[arg-type]
        inf = self.inf_cfg
        preds: list[np.ndarray] = []

        for start in range(0, len(inputs), batch_size):
            chunk = inputs[start : start + batch_size]
            langs = torch.tensor(
                [lang_to_id(it.get("lang"), it.get("src")) for it in chunk],
                dtype=torch.long,
                device=self.device,
            )
            txt = self.text([str(it.get("text", "")) for it in chunk], langs, device=self.device)
            tokens = txt["tokens"].half().float()
            tmask = txt["mask"]

            h_text, _ = self.transducer.encode_text(tokens, tmask, langs)
            el_frames, psi = self.transducer.duration_field.predict_frames(h_text, tmask, langs, stride=stride)
            if override_frames is not None:
                frames = torch.tensor(
                    [max(4, (int(f) // (2 * stride)) * (2 * stride)) for f in override_frames[start : start + len(chunk)]],
                    dtype=torch.long,
                    device=self.device,
                )
            elif inf.get("use_elastic_duration", True):
                frames = el_frames
            else:
                frames = self.a4_duration.predict_frames(
                    masked_text_mean(txt["tokens"], txt["mask"]), langs, txt["lengths"]
                )

            tok_lens = (frames // stride).clamp_min(2)
            mmask = torch.arange(int(tok_lens.max()), device=self.device)[None] < tok_lens[:, None]
            phase_arg = psi if inf.get("use_elastic_phase", True) else None
            st = self.transducer.decode_states(h_text, tmask, langs, mmask, text_phase=phase_arg)

            if inf.get("mode", "flow") == "anchor" or self.flow_head is None:
                y = st["mu_anchor"]
            else:
                noises = []
                for it, ln in zip(chunk, tok_lens.tolist(), strict=True):
                    cid = f"{it.get('src', 'phoenix')}:{it['name']}"
                    gen = torch.Generator().manual_seed(stable_sample_seed(cid, self.seed, draw))
                    noises.append(torch.randn(ln, self.transducer.latent_dim, generator=gen))
                noise = pad_sequence(noises, batch_first=True).to(self.device)
                y = self.flow_head.sample_rollout(
                    st["z_kin"],
                    st["mu_anchor"],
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
