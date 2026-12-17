"""Standalone 1-pass inference bundler for Articulated Semantic-Bridge Path Field (BridgePathField).

Uses ONLY frozen text encoder, frozen duration head, BridgePathField, articulator physical readouts,
inverse latent standardizer, and frozen A4 decoder — ZERO flow DiT, ZERO teacher checkpoints.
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
from ..core.optim import atomic_torch_save
from .bridge_path import BridgePathField, condition_articulator_bridge


def pack_bridge_checkpoint(
    a4_model_pt: str | Path,
    bridge_ckpt_pt: str | Path,
    out_pt: str | Path,
    *,
    temperature: float = 0.56,
    temp_hand: float | None = 0.68,
    use_bridge: bool = True,
    bins_body: int = 4,
    bins_hand: int = 3,
    slack_body: float = 0.14,
    slack_hand: float = 0.35,
) -> Path:
    """Pack a self-contained teacher-free, flow-free 1-pass BridgeSigner checkpoint."""
    a4 = torch.load(a4_model_pt, map_location="cpu", weights_only=True, mmap=True)
    br = torch.load(bridge_ckpt_pt, map_location="cpu", weights_only=True)
    if a4["standardizer_meta"] != br["stats"]:
        raise ValueError("Bridge checkpoint stats do not match A4 codec standardizer metadata")
    hp = a4["hparams"]
    dec_weights = {k: v for k, v in a4["codec"].items() if k.startswith(("dec_", "readout"))}
    payload = {
        "version": 1,
        "kind": "articulated_bridge_field",
        "decoder": dec_weights,
        "scale": a4["standardizer"],
        "standardizer_meta": a4["standardizer_meta"],
        "duration": a4["duration"],
        "text": hp["text"],
        "duration_cfg": hp["duration"],
        "codec_cfg": hp["codec"],
        "bridge": br,
        "inference": {
            "temperature": float(temperature),
            "temp_hand": None if temp_hand is None else float(temp_hand),
            "use_bridge": bool(use_bridge),
            "bins_body": int(bins_body),
            "bins_hand": int(bins_hand),
            "slack_body": float(slack_body),
            "slack_hand": float(slack_hand),
        },
    }
    return atomic_torch_save(payload, out_pt)


class BridgeSigner:
    """1-pass teacher-free, flow-free inference for Articulated Semantic-Bridge Path Field."""

    def __init__(self, bundle_path: str | Path, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        state = torch.load(bundle_path, map_location="cpu", weights_only=True)
        if state.get("kind") != "articulated_bridge_field" or state.get("version") != 1:
            raise ValueError(f"Unsupported BridgeSigner bundle: {bundle_path}")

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
        self.duration = DurationPredictor(self.text.output_dim, **dc)
        self.duration.load_state_dict(state["duration"], strict=True)
        self.duration.to(self.device).eval()

        self.codec = build_codec(state["codec_cfg"])
        missing, unexpected = self.codec.load_state_dict(state["decoder"], strict=False)
        if unexpected or any(k.startswith(("dec_", "readout")) for k in missing):
            raise ValueError("Incomplete decoder weights in BridgeSigner bundle")
        self.codec.to(self.device).eval()

        self.scale = LatentStandardizer(dim=int(self.codec.latent_dim))  # type: ignore[arg-type]
        self.scale.load_state_dict(state["scale"], strict=True)
        self.scale.to(self.device)

        br = state["bridge"]
        self.net = BridgePathField(**br["arch"]).to(self.device).eval()
        self.net.load_state_dict(br["net"], strict=True)
        self.readouts = {
            k: tuple(t.to(self.device) for t in v) for k, v in br["readouts"].items()
        }
        self.seed = int(br["seed"])
        self.inf_cfg: dict[str, Any] = dict(state["inference"])

    @torch.no_grad()
    def generate(
        self,
        inputs: Sequence[dict[str, Any]],
        *,
        draw: int = 0,
        batch_size: int = 32,
    ) -> list[np.ndarray]:
        if not inputs:
            return []
        stride = int(self.codec.stride)  # type: ignore[arg-type]
        preds: list[np.ndarray] = []
        inf = self.inf_cfg
        for start in range(0, len(inputs), batch_size):
            chunk = inputs[start : start + batch_size]
            langs = torch.tensor(
                [lang_to_id(it.get("lang"), it.get("src")) for it in chunk],
                dtype=torch.long,
                device=self.device,
            )
            txt = self.text([str(it.get("text", "")) for it in chunk], langs, device=self.device)
            frames = self.duration.predict_frames(
                masked_text_mean(txt["tokens"], txt["mask"]), langs, txt["lengths"]
            )
            tok_lens = (frames // stride).clamp_min(1)
            mask = torch.arange(int(tok_lens.max()), device=self.device)[None] < tok_lens[:, None]

            mu, load = self.net(txt["tokens"].half().float(), txt["mask"], langs, mask)
            noises = []
            for it, ln in zip(chunk, tok_lens.tolist(), strict=True):
                cid = f"{it.get('src', 'phoenix')}:{it['name']}"
                gen = torch.Generator().manual_seed(stable_sample_seed(cid, self.seed, draw))
                noises.append(torch.randn(ln + 2 * self.net.radius, self.net.n_drivers, generator=gen))
            noise = pad_sequence(noises, batch_first=True).transpose(1, 2).to(self.device)

            if inf["use_bridge"]:
                h = condition_articulator_bridge(
                    load,
                    mask,
                    self.net.bank,
                    noise,
                    self.readouts,
                    bins_body=inf["bins_body"],
                    bins_hand=inf["bins_hand"],
                    slack_body=inf["slack_body"],
                    slack_hand=inf["slack_hand"],
                )
                delta = (load @ h.unsqueeze(-1)).squeeze(-1)
            else:
                delta = (load @ self.net.drive_filters(noise).unsqueeze(-1)).squeeze(-1)
            t_b = float(inf["temperature"])
            t_h = float(inf["temp_hand"]) if inf.get("temp_hand") is not None else t_b
            if t_h != t_b and delta.shape[-1] == 96:
                scale_t = delta.new_tensor([t_b] * 24 + [t_h] * 48 + [t_b] * 24)
                y = mu + delta * scale_t
            else:
                y = mu + t_b * delta

            poses = self.codec.decode(self.scale.inverse(y, mask), mask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(np.ascontiguousarray(row[:nf], dtype=np.float32))
        return preds
