"""Text encoders: SOKE mBART encoder (benchmark standard) and lightweight byte encoder for tests."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import torch
from torch import Tensor, nn

MBART_LANGUAGES = ("de_DE", "zh_CN", "en_XX")


class TextEncoder(nn.Module):
    """SOKE compact mBART encoder with the released tokenizer ID remapping."""

    def __init__(self, model: str, max_tokens: int, *, finetune: bool = True):
        super().__init__()
        from transformers import MBartForConditionalGeneration, MBartTokenizer

        self.max_tokens = int(max_tokens)
        self.finetune = bool(finetune)
        path = Path(os.environ.get("SIGNRAE_MBART", model)).expanduser()
        self.tokenizer = MBartTokenizer.from_pretrained(
            path, local_files_only=True, fix_mistral_regex=False
        )
        self.encoder = MBartForConditionalGeneration.from_pretrained(
            path, local_files_only=True
        ).get_encoder()
        self.output_dim = int(self.encoder.config.d_model)
        with (path / "map_ids.pkl").open("rb") as f:
            self.id_map = pickle.load(f)
        self.pad_id = int(self.id_map[self.tokenizer.pad_token_id])
        self.unk_id = int(self.id_map[self.tokenizer.unk_token_id])
        if not self.finetune:
            self.encoder.requires_grad_(False)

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
        ids = torch.tensor(
            [r + [self.pad_id] * (size - len(r)) for r in rows],
            device=languages.device,
            dtype=torch.long,
        )
        mask = ids != self.pad_id
        if not self.finetune:
            self.encoder.eval()
            with torch.no_grad():
                tokens = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state
        else:
            tokens = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state
        return tokens.float(), mask


class ByteTextEncoder(nn.Module):
    """Lightweight deterministic UTF-8 byte encoder used ONLY for offline synthetic unit tests."""

    def __init__(self, max_tokens: int = 128, byte_dim: int = 64, *, finetune: bool = True):
        super().__init__()
        self.max_tokens = int(max_tokens)
        self.output_dim = int(byte_dim)
        self.finetune = bool(finetune)
        self.encoder = nn.Sequential(
            nn.Embedding(257, self.output_dim, padding_idx=256),
            nn.LayerNorm(self.output_dim),
        )
        if not self.finetune:
            self.encoder.requires_grad_(False)

    def forward(self, texts: list[str], languages: Tensor) -> tuple[Tensor, Tensor]:
        rows = []
        for text in texts:
            encoded = list(text.encode("utf-8")[: self.max_tokens]) or [32]
            rows.append(encoded)
        size = max(map(len, rows))
        ids = torch.tensor(
            [r + [256] * (size - len(r)) for r in rows],
            device=languages.device,
            dtype=torch.long,
        )
        mask = ids != 256
        tokens = self.encoder(ids)
        return tokens.float(), mask


def build_text_encoder(text_args: dict, *, finetune: bool = True) -> nn.Module:
    backend = text_args.get("backend", "mbart")
    if backend == "mbart":
        return TextEncoder(text_args["model"], text_args["max_tokens"], finetune=finetune)
    if backend == "byte":
        return ByteTextEncoder(
            text_args.get("max_tokens", 128),
            text_args.get("byte_dim", 64),
            finetune=finetune,
        )
    raise ValueError(f"Unsupported text backend {backend!r}")


def masked_pool(tokens: Tensor, mask: Tensor) -> Tensor:
    weight = mask.to(tokens.dtype).unsqueeze(-1)
    return (tokens * weight).sum(1) / weight.sum(1).clamp_min(1)
