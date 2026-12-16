"""Reproducible SentencePiece -> full mBART-large-cc25 text encoding and feature caching.

Follows docs/proposal11_motion_alignment/05_flow.md §2 and 07_audit.md §6:
  - Uses ``sentencepiece.bpe.model`` directly to produce string pieces, maps via the
    full mBART vocabulary ``convert_tokens_to_ids``, and appends ``[eos_id, lang_id]``.
  - Never uses SOKE's compact ``map_ids.pkl`` table for the full vocabulary.
  - Supports dynamic batch padding up to ``max_tokens=288`` and logs truncation counts.
  - Provides a lightweight ``backend="bytes"`` encoder for fast offline CPU unit tests.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from .datasets import LANGUAGES

DEFAULT_MBART_REPO = "facebook/mbart-large-cc25"
DEFAULT_MBART_REVISION = "f417e5563320b2cc8aabe4329d986b238809067f"


def normalize_sentence_text(text: str) -> str:
    """Unicode NFC + whitespace normalization for multi-positive contrastive matching."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def is_punctuation_or_space(piece: str) -> bool:
    """Return True if a SentencePiece token (stripped of leading U+2581) has no letter/number."""
    cleaned = piece.lstrip("\u2581").strip()
    if not cleaned:
        return True
    for ch in cleaned:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            return False
    return True


def resolve_mbart_snapshot(
    pretrained: str = DEFAULT_MBART_REPO,
    revision: str | None = DEFAULT_MBART_REVISION,
    local_path: str | Path | None = None,
) -> Path:
    """Locate a local mBART snapshot directory (explicit path or Hugging Face cache)."""
    if local_path is not None:
        p = Path(local_path).expanduser()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"Configured mBART local_path not found: {p}")

    direct = Path(pretrained).expanduser()
    if direct.is_dir():
        return direct

    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / (
        "models--" + pretrained.replace("/", "--")
    )
    if revision is not None:
        snap = hub_dir / "snapshots" / revision
        if snap.is_dir():
            return snap
    snaps_root = hub_dir / "snapshots"
    if snaps_root.is_dir():
        candidates = sorted(p for p in snaps_root.iterdir() if p.is_dir())
        if candidates:
            return candidates[-1]
    raise FileNotFoundError(
        f"Local mBART snapshot not found for {pretrained!r} (revision={revision!r}) under {hub_dir}"
    )


class SentencePieceMBartTokenizer:
    """Exact SentencePiece -> full mBART token ID tokenizer (05_flow.md §2, 07_audit.md §6)."""

    VERSION = "sentencepiece_pieces_to_full_mbart_ids_v1"

    def __init__(
        self,
        snapshot_dir: str | Path,
        *,
        max_tokens: int = 288,
        languages: Sequence[str] = LANGUAGES,
        stop_pieces: set[str] | None = None,
    ):
        import sentencepiece as spm
        from transformers import MBartTokenizer

        if max_tokens < 4:
            raise ValueError(f"max_tokens must be >= 4, got {max_tokens}")
        self.snapshot_dir = Path(snapshot_dir)
        sp_file = self.snapshot_dir / "sentencepiece.bpe.model"
        if not sp_file.is_file():
            raise FileNotFoundError(f"Missing SentencePiece model: {sp_file}")
        if (self.snapshot_dir / "map_ids.pkl").is_file():
            raise ValueError(
                f"Refusing compact SOKE map_ids.pkl directory {self.snapshot_dir}; "
                "use the full facebook/mbart-large-cc25 snapshot."
            )

        self.max_tokens = int(max_tokens)
        self.languages = tuple(languages)
        self.stop_pieces = set(stop_pieces) if stop_pieces is not None else set()
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_file))
        self._hf_tok = MBartTokenizer.from_pretrained(
            self.snapshot_dir,
            local_files_only=True,
            fix_mistral_regex=False,
        )
        self.pad_token_id = int(self._hf_tok.pad_token_id)
        self.eos_token_id = int(self._hf_tok.eos_token_id)
        self.unk_token_id = int(self._hf_tok.unk_token_id)
        self.bos_token_id = int(self._hf_tok.bos_token_id)
        self.lang_token_ids = {
            lang: int(self._hf_tok.convert_tokens_to_ids(lang)) for lang in self.languages
        }
        self.special_ids = {
            self.pad_token_id,
            self.eos_token_id,
            self.unk_token_id,
            self.bos_token_id,
            *self.lang_token_ids.values(),
        }
        self.truncated_count = 0

    def encode_one(self, text: str, lang_id: int) -> tuple[list[int], list[bool]]:
        """Encode one sentence -> (token_ids, content_mask) matching 07_audit.md §6."""
        lang = self.languages[int(lang_id)]
        pieces = self.sp.encode(text, out_type=str)
        limit = self.max_tokens - 2
        if len(pieces) > limit:
            pieces = pieces[:limit]
            self.truncated_count += 1

        ids: list[int] = []
        content: list[bool] = []
        for piece in pieces:
            tid = self._hf_tok.convert_tokens_to_ids(piece)
            if tid is None:
                tid = self.unk_token_id
            tid = int(tid)
            ids.append(tid)
            is_content = (
                tid not in self.special_ids
                and piece not in self.stop_pieces
                and not is_punctuation_or_space(piece)
            )
            content.append(is_content)

        ids.append(self.eos_token_id)
        content.append(False)
        ids.append(self.lang_token_ids[lang])
        content.append(False)
        return ids, content

    def encode_batch(
        self,
        texts: Sequence[str],
        lang_ids: Sequence[int],
    ) -> tuple[list[list[int]], list[list[bool]]]:
        all_ids: list[list[int]] = []
        all_content: list[list[bool]] = []
        for text, lid in zip(texts, lang_ids, strict=True):
            ids, content = self.encode_one(text, int(lid))
            all_ids.append(ids)
            all_content.append(content)
        return all_ids, all_content

    def fingerprint(self, sample_ids: Sequence[Sequence[int]]) -> str:
        """SHA-256 fingerprint of tokenizer version + encoded token IDs."""
        h = hashlib.sha256()
        h.update(self.VERSION.encode("utf-8"))
        for row in sample_ids:
            h.update(json.dumps(list(row)).encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()


class FrozenTextEncoder(nn.Module):
    """Frozen multilingual text encoder (mBART-large-cc25 or offline byte backend for tests).

    Returns a dict with:
      - ``tokens``: [B, L, D] contextual hidden states (float32)
      - ``input_embeddings``: [B, L, D] token lookup embeddings before contextual layers (float32)
      - ``mask``: [B, L] bool valid (non-pad) token mask
      - ``content_mask``: [B, L] bool content-piece mask (excluding special/punct/stop pieces)
      - ``token_ids``: [B, L] int64 token IDs
      - ``lengths``: [B] int64 valid token counts
    """

    def __init__(
        self,
        backend: str = "mbart",
        *,
        pretrained: str = DEFAULT_MBART_REPO,
        revision: str | None = DEFAULT_MBART_REVISION,
        local_path: str | Path | None = None,
        max_tokens: int = 288,
        byte_dim: int = 128,
        languages: Sequence[str] = LANGUAGES,
        stop_pieces: set[str] | None = None,
    ):
        super().__init__()
        if max_tokens < 4:
            raise ValueError(f"max_tokens must be >= 4, got {max_tokens}")
        self.backend = backend
        self.max_tokens = int(max_tokens)
        self.languages = tuple(languages)

        if backend == "bytes":
            # Deterministic frozen random-projection byte table for fast offline CPU tests
            self.pad_id = 257
            self.eos_id = 256
            self.output_dim = int(byte_dim)
            self.embed = nn.Embedding(258, self.output_dim)
            self.pos = nn.Embedding(self.max_tokens, self.output_dim)
            self.context_proj = nn.Linear(self.output_dim, self.output_dim)
            self.tokenizer = None
            self.requires_grad_(False)
            self.eval()
        elif backend == "mbart":
            from transformers import MBartForConditionalGeneration

            snapshot = resolve_mbart_snapshot(pretrained, revision, local_path)
            self.tokenizer = SentencePieceMBartTokenizer(
                snapshot,
                max_tokens=max_tokens,
                languages=languages,
                stop_pieces=stop_pieces,
            )
            self.encoder = MBartForConditionalGeneration.from_pretrained(
                snapshot, local_files_only=True
            ).get_encoder()
            self.output_dim = int(self.encoder.config.d_model)
            self.pad_id = self.tokenizer.pad_token_id
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        else:
            raise ValueError(f"Unsupported text backend {backend!r}; expected 'mbart' or 'bytes'")

    def train(self, mode: bool = True):
        # Always keep frozen text encoder in eval mode.
        super().train(False)
        return self

    def _tokenize_bytes(
        self, texts: Sequence[str], lang_ids: Sequence[int]
    ) -> tuple[list[list[int]], list[list[bool]]]:
        all_ids: list[list[int]] = []
        all_content: list[list[bool]] = []
        limit = self.max_tokens - 1
        for text, _lid in zip(texts, lang_ids, strict=True):
            raw = text.encode("utf-8")[:limit]
            ids = list(raw) + [self.eos_id]
            content = [chr(b).isalnum() for b in raw] + [False]
            all_ids.append(ids)
            all_content.append(content)
        return all_ids, all_content

    @torch.no_grad()
    def forward(
        self,
        texts: Sequence[str],
        lang_ids: Tensor | Sequence[int],
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, Tensor]:
        if isinstance(lang_ids, Tensor):
            lang_list = lang_ids.detach().cpu().tolist()
            target_device = lang_ids.device if device is None else torch.device(device)
        else:
            lang_list = [int(x) for x in lang_ids]
            target_device = (
                next(self.parameters()).device if device is None else torch.device(device)
            )

        if self.backend == "bytes":
            rows, content_rows = self._tokenize_bytes(texts, lang_list)
        else:
            assert self.tokenizer is not None
            rows, content_rows = self.tokenizer.encode_batch(texts, lang_list)

        max_len = max(len(r) for r in rows)
        bsz = len(rows)
        ids = torch.full((bsz, max_len), self.pad_id, dtype=torch.long, device=target_device)
        content_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=target_device)
        lengths = torch.tensor([len(r) for r in rows], dtype=torch.long, device=target_device)
        for i, (r, cm) in enumerate(zip(rows, content_rows, strict=True)):
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=target_device)
            content_mask[i, : len(cm)] = torch.tensor(cm, dtype=torch.bool, device=target_device)
        mask = ids != self.pad_id

        if self.backend == "bytes":
            inp_emb = self.embed(ids).float()
            pos = torch.arange(max_len, device=target_device)
            tokens = torch.tanh(self.context_proj(inp_emb + self.pos(pos))).float()
            tokens = tokens * mask.unsqueeze(-1).float()
            inp_emb = inp_emb * mask.unsqueeze(-1).float()
        else:
            # Always run frozen mBART encoder in FP32 to prevent drift across resumes.
            inp_emb = self.encoder.embed_tokens(ids).float()
            out = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            tokens = out.float() * mask.unsqueeze(-1).float()
            inp_emb = inp_emb * mask.unsqueeze(-1).float()

        return {
            "tokens": tokens,
            "input_embeddings": inp_emb,
            "mask": mask,
            "content_mask": content_mask & mask,
            "token_ids": ids,
            "lengths": lengths,
        }


def masked_text_mean(tokens: Tensor, mask: Tensor) -> Tensor:
    """Mean-pool [B, L, D] text tokens over valid mask [B, L] in FP32."""
    w = mask.to(dtype=torch.float32).unsqueeze(-1)
    return (tokens.float() * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


class TextFeatureCache:
    """Versioned disk/memory cache of frozen text features keyed by (source, split, name)."""

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._mem: dict[tuple[str, str, str], dict[str, Tensor]] = {}
        self.metadata: dict[str, object] = {}

    def build_and_save(
        self,
        encoder: FrozenTextEncoder,
        records: Sequence[tuple[tuple[str, str, str], str, int]],
        *,
        batch_size: int = 64,
        device: torch.device | str = "cpu",
        save_fp16: bool = True,
    ) -> None:
        encoder = encoder.to(device).eval()
        all_ids_for_hash: list[list[int]] = []
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            keys = [c[0] for c in chunk]
            texts = [c[1] for c in chunk]
            lids = [c[2] for c in chunk]
            out = encoder(texts, lids, device=device)
            for i, key in enumerate(keys):
                ln = int(out["lengths"][i].item())
                tok = out["tokens"][i, :ln].cpu()
                inp = out["input_embeddings"][i, :ln].cpu()
                cm = out["content_mask"][i, :ln].cpu()
                tids = out["token_ids"][i, :ln].cpu()
                all_ids_for_hash.append(tids.tolist())
                entry = {
                    "tokens": tok.half() if save_fp16 else tok.float(),
                    "input_embeddings": inp.half() if save_fp16 else inp.float(),
                    "content_mask": cm,
                    "token_ids": tids,
                    "length": torch.tensor(ln, dtype=torch.long),
                }
                self._mem[key] = entry

        h = hashlib.sha256()
        for row in all_ids_for_hash:
            h.update(json.dumps(row).encode("utf-8"))
        self.metadata = {
            "backend": encoder.backend,
            "max_tokens": encoder.max_tokens,
            "output_dim": encoder.output_dim,
            "num_items": len(self._mem),
            "token_ids_sha256": h.hexdigest(),
            "tokenizer_version": (
                encoder.tokenizer.VERSION if encoder.tokenizer is not None else "bytes"
            ),
        }
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_pt = self.cache_dir / "text_cache.pt.tmp"
            final_pt = self.cache_dir / "text_cache.pt"
            torch.save({"metadata": self.metadata, "items": self._mem}, tmp_pt)
            tmp_pt.replace(final_pt)

    def load(self) -> None:
        if self.cache_dir is None:
            raise ValueError("cache_dir is None")
        payload = torch.load(self.cache_dir / "text_cache.pt", map_location="cpu", weights_only=True)
        self.metadata = payload["metadata"]
        self._mem = payload["items"]

    def get(self, key: tuple[str, str, str]) -> dict[str, Tensor] | None:
        return self._mem.get(key)

    def __len__(self) -> int:
        return len(self._mem)
