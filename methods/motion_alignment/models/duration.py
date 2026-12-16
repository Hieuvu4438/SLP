"""Multilingual clip duration predictor (05_flow.md §2, 06_experiments.md §1).

Architecture:
  concat([mean_text (text_dim), lang_emb (32), log(1 + n_text) (1)]) -> 1057 (for mBART 1024)
  -> Linear(1057 -> 256) -> GELU -> Dropout(0.1) -> Linear(256 -> 1)

Predicts q = log(T / 4) trained with SmoothL1(beta=0.2).
At inference: K = clip(round(exp(q_hat)), 10, 100), T_hat = 4 * K.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DurationPredictor(nn.Module):
    def __init__(
        self,
        text_dim: int = 1024,
        *,
        lang_dim: int = 32,
        num_langs: int = 3,
        hidden: int = 256,
        dropout: float = 0.1,
        huber_beta: float = 0.2,
        min_units: int = 10,
        max_units: int = 100,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.lang_dim = int(lang_dim)
        self.num_langs = int(num_langs)
        self.huber_beta = float(huber_beta)
        self.min_units = int(min_units)
        self.max_units = int(max_units)

        self.lang_emb = nn.Embedding(self.num_langs, self.lang_dim)
        in_dim = self.text_dim + self.lang_dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, int(hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, mean_text: Tensor, lang_ids: Tensor, text_lengths: Tensor) -> Tensor:
        """Return predicted log-units q_hat = log(T / 4) of shape [B] in FP32."""
        le = self.lang_emb(lang_ids.long())
        log_nt = torch.log1p(text_lengths.to(dtype=mean_text.dtype)).unsqueeze(-1)
        feat = torch.cat([mean_text, le.to(dtype=mean_text.dtype), log_nt], dim=-1)
        return self.net(feat).squeeze(-1).float()

    def compute_loss(
        self,
        mean_text: Tensor,
        lang_ids: Tensor,
        text_lengths: Tensor,
        target_frames: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute SmoothL1 loss on q = log(T / 4) in FP32. Returns (loss, q_hat)."""
        q_hat = self.forward(mean_text, lang_ids, text_lengths)
        q_true = torch.log(target_frames.float().clamp_min(4.0) / 4.0)
        loss = F.smooth_l1_loss(q_hat, q_true, beta=self.huber_beta)
        return loss, q_hat

    @torch.no_grad()
    def predict_frames(
        self,
        mean_text: Tensor,
        lang_ids: Tensor,
        text_lengths: Tensor,
    ) -> Tensor:
        """Predict frame lengths T_hat = 4 * clip(round(exp(q_hat)), min_units, max_units)."""
        q_hat = self.forward(mean_text, lang_ids, text_lengths)
        units = torch.round(torch.exp(q_hat.clamp(-4.0, 8.0))).long()
        units = units.clamp(self.min_units, self.max_units)
        return units * 4

    @staticmethod
    def diagnostics(
        pred_frames: Tensor,
        target_frames: Tensor,
        *,
        min_units: int = 10,
        max_units: int = 100,
    ) -> dict[str, float]:
        pf = pred_frames.float()
        tf = target_frames.float()
        diff = pf - tf
        return {
            "mae_frames": float(diff.abs().mean().item()),
            "bias_frames": float(diff.mean().item()),
            "clip_low_rate": float((pred_frames <= min_units * 4).float().mean().item()),
            "clip_high_rate": float((pred_frames >= max_units * 4).float().mean().item()),
        }
