"""Standalone inference bundler & runner for Method 7: UniPropFlow.

Packs a single self-contained, teacher-free, VQ-free checkpoint combining:
  - Unified Multilingual Continuous Codec Decoder (from Continuous-GET co-adapted multilingual codec)
  - Unified LatentStandardizer
  - Frozen mBART-large-cc25 text encoder
  - Corpus-adapted (multilingually pretrained) PropFlowTransducer + 4-step 3D Proprioceptive Flow Head
  - Optional A4 DurationPredictor fallback (or built-in Elastic Lexical-Duration Field)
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
from ..propflow_sign.model import PropFlowTransducer
from .anti_collapse import make_null_text, sample_rollout_cfg


def pack_unipropflow_checkpoint(
    uni_codec_pt: str | Path,
    uniprop_ckpt_pt: str | Path,
    out_pt: str | Path,
    *,
    a4_duration_pt: str | Path | None = None,
    steps: int = 4,
    sigma_body: float = 0.22,
    sigma_hand: float = 0.48,
    vel_scale: float = 1.0,
    cfg_scale: float = 1.0,
    use_feedback: bool = True,
    use_elastic_duration: bool = True,
    mode: str = "flow",
) -> Path:
    """Pack a standalone UniPropFlow checkpoint bundle."""
    uc = torch.load(uni_codec_pt, map_location="cpu", weights_only=True)
    up = torch.load(uniprop_ckpt_pt, map_location="cpu", weights_only=True)
    if uc["standardizer_meta"] != up["stats"]:
        raise ValueError("UniPropFlow checkpoint stats do not match unified codec standardizer metadata")

    dec_weights = {k: v for k, v in uc["codec"].items() if k.startswith(("dec_", "readout"))}
    dur_sd = None
    dur_cfg = None
    text_cfg = uc["text_cfg"]
    if a4_duration_pt is not None:
        a4 = torch.load(a4_duration_pt, map_location="cpu", weights_only=True, mmap=True)
        dur_sd = a4["duration"]
        dur_cfg = a4["hparams"]["duration"]
        text_cfg = a4["hparams"]["text"]

    payload = {
        "version": 1,
        "kind": "unipropflow",
        "decoder": dec_weights,
        "scale": uc["standardizer"],
        "standardizer_meta": uc["standardizer_meta"],
        "codec_cfg": uc["codec_cfg"],
        "text": text_cfg,
        "a4_duration": dur_sd,
        "a4_duration_cfg": dur_cfg,
        "unipropflow": up,
        "inference": {
            "steps": int(steps),
            "sigma_body": float(sigma_body),
            "sigma_hand": float(sigma_hand),
            "vel_scale": float(vel_scale),
            "cfg_scale": float(cfg_scale),
            "use_feedback": bool(use_feedback),
            "use_elastic_duration": bool(use_elastic_duration),
            "mode": str(mode),
        },
    }
    return atomic_torch_save(payload, out_pt)


class UniPropFlowSigner:
    """Standalone VQ-free 4-step Multilingual 3D Proprioceptive Feedback Signer."""

    def __init__(self, bundle_path: str | Path, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        state = torch.load(bundle_path, map_location="cpu", weights_only=True)
        if state.get("kind") != "unipropflow" or state.get("version") != 1:
            raise ValueError(f"Unsupported UniPropFlowSigner bundle: {bundle_path}")

        tc = state["text"]
        self.text = FrozenTextEncoder(
            backend=tc["backend"],
            pretrained=tc.get("pretrained", "facebook/mbart-large-cc25"),
            revision=tc.get("revision"),
            max_tokens=int(tc.get("max_tokens", 288)),
            byte_dim=int(tc.get("byte_dim", 128)),
            languages=tuple(tc.get("languages", ("de_DE", "zh_CN", "en_XX"))),
        ).to(self.device).eval()

        self.a4_duration: DurationPredictor | None = None
        if state.get("a4_duration") is not None and state.get("a4_duration_cfg") is not None:
            dc = {k: v for k, v in state["a4_duration_cfg"].items() if k != "train"}
            self.a4_duration = DurationPredictor(self.text.output_dim, **dc)
            self.a4_duration.load_state_dict(state["a4_duration"], strict=True)
            self.a4_duration.to(self.device).eval()

        self.codec = build_codec(state["codec_cfg"])
        missing, unexpected = self.codec.load_state_dict(state["decoder"], strict=False)
        if unexpected or any(k.startswith(("dec_", "readout")) for k in missing):
            raise ValueError("Incomplete decoder weights in UniPropFlowSigner bundle")
        self.codec.to(self.device).eval()

        self.scale = LatentStandardizer(dim=int(self.codec.latent_dim))  # type: ignore[arg-type]
        self.scale.load_state_dict(state["scale"], strict=True)
        self.scale.to(self.device)

        up = state["unipropflow"]
        self.transducer = PropFlowTransducer(**up["arch"]).to(self.device).eval()
        self.transducer.load_state_dict(up["transducer"], strict=True)

        self.flow_head: ArticulatedKinematicFlowHead | None = None
        if up.get("flow_head") is not None:
            self.flow_head = ArticulatedKinematicFlowHead(**up["flow_arch"]).to(self.device).eval()
            self.flow_head.load_state_dict(up["flow_head"], strict=True)

        self.seed = int(up.get("seed", 0))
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
            elif inf.get("use_elastic_duration", True) or self.a4_duration is None:
                frames = el_frames
            else:
                frames = self.a4_duration.predict_frames(
                    masked_text_mean(txt["tokens"], txt["mask"]), langs, txt["lengths"]
                )

            tok_lens = (frames // stride).clamp_min(2)
            mmask = torch.arange(int(tok_lens.max()), device=self.device)[None] < tok_lens[:, None]
            st = self.transducer.decode_states(h_text, tmask, langs, mmask, text_phase=psi)

            if inf.get("mode", "flow") == "anchor" or self.flow_head is None:
                y = st["mu_anchor"]
            else:
                noises = []
                for it, ln in zip(chunk, tok_lens.tolist(), strict=True):
                    cid = f"{it.get('src', 'phoenix')}:{it['name']}"
                    gen = torch.Generator().manual_seed(stable_sample_seed(cid, self.seed, draw))
                    noises.append(torch.randn(ln, self.transducer.latent_dim, generator=gen))
                noise = pad_sequence(noises, batch_first=True).to(self.device)
                cfg_s = float(inf.get("cfg_scale", 1.0))
                z_u = mu_u = None
                if cfg_s != 1.0:
                    ntxt, nmask = make_null_text(tokens, tmask)
                    h_u, dur_u = self.transducer.encode_text(ntxt, nmask, langs)
                    st_u = self.transducer.decode_states(h_u, nmask, langs, mmask, text_phase=dur_u["psi"])
                    z_u, mu_u = st_u["z_kin"], st_u["mu_anchor"]
                y = sample_rollout_cfg(
                    self.flow_head,
                    st["z_kin"],
                    st["mu_anchor"],
                    mmask,
                    z_uncond=z_u,
                    mu_uncond=mu_u,
                    cfg_scale=cfg_s,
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
