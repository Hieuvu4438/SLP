"""Fine-tuned SOKE mBART encoder with the released tokenizer ID remapping."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import torch
from torch import Tensor, nn

MBART_LANGUAGES = ("de_DE", "zh_CN", "en_XX")


class TextEncoder(nn.Module):
    def __init__(self, model: str, max_tokens: int):
        super().__init__()
        from transformers import MBartForConditionalGeneration, MBartTokenizer

        self.max_tokens = max_tokens
        path = Path(os.environ.get("SIGNRAE_MBART", model)).expanduser()
        self.tokenizer = MBartTokenizer.from_pretrained(path, local_files_only=True,
                                                       fix_mistral_regex=False)
        self.encoder = MBartForConditionalGeneration.from_pretrained(
            path, local_files_only=True).get_encoder()
        self.output_dim = self.encoder.config.d_model
        with (path / "map_ids.pkl").open("rb") as f:
            self.id_map = pickle.load(f)
        self.pad_id = self.id_map[self.tokenizer.pad_token_id]
        self.unk_id = self.id_map[self.tokenizer.unk_token_id]

    def tokenize(self, texts: list[str], languages: list[int]) -> list[list[int]]:
        rows = []
        for text, lang in zip(texts, languages, strict=True):
            self.tokenizer.src_lang = MBART_LANGUAGES[lang]
            ids = self.tokenizer(text, truncation=True, max_length=self.max_tokens).input_ids
            ids = [self.id_map.get(i, self.unk_id) for i in ids]
            rows.append(ids)
        return rows

    def forward(self, texts: list[str], languages: Tensor) -> tuple[Tensor, Tensor]:
        """-> tokens [B, L, D] (float32), valid mask [B, L]."""
        rows = self.tokenize(texts, languages.tolist())
        size = max(map(len, rows))
        ids = torch.tensor([r + [self.pad_id] * (size - len(r)) for r in rows],
                           device=languages.device)
        mask = ids != self.pad_id
        tokens = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state
        return tokens.float(), mask


def masked_pool(tokens: Tensor, mask: Tensor) -> Tensor:
    weight = mask.to(tokens.dtype).unsqueeze(-1)
    return (tokens * weight).sum(1) / weight.sum(1).clamp_min(1)
