"""LoRA-adapted Bidirectional Qwen3-0.6B backbone & Elastic Lexical-Duration Field for KineFlow-LLM.

Uses the exact pretrained `Qwen3-0.6B-Base-en-zh-de` checkpoint (same backbone as MaDiS and SEEL)
with two core architectural innovations:
  1. Elastic Lexical-Duration Field: predicts non-negative per-token sign durations d_j >= 0 from
     bidirectional Qwen3 token states, summing to total sequence length S_hat AND inducing learned
     non-uniform semantic phase coordinates psi_j in [0, 1] for motion-text alignment.
  2. Single-Pass Bidirectional Continuous Semantic-State Transducer: concatenates phase-encoded
     text tokens with S continuous motion query tokens and runs ONE bidirectional pass through all
     28 LoRA-adapted Qwen3 layers to emit semantic world states Z_LLM [B, S, 1024] and a
     part-factored kinematic anchor mu_anchor [B, S, 96] (zero VQ quantization!).
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

DEFAULT_QWEN_PATH = "third_party/MaDiS/deps/Qwen3-0.6B-Base-en-zh-de"
PART_DIMS: tuple[int, int, int, int] = (24, 24, 24, 24)


class LoRALinear(nn.Module):
    """Parameter-efficient low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / max(1, self.r)
        self.drop = nn.Dropout(float(dropout))
        self.lora_a = nn.Linear(base.in_features, self.r, bias=False)
        self.lora_b = nn.Linear(self.r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        delta = self.lora_b(self.lora_a(self.drop(x).to(self.lora_a.weight.dtype))) * self.scale
        return out + delta.to(out.dtype)


def inject_qwen_lora(
    model: nn.Module,
    *,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    target_names: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    train_norms: bool = True,
) -> None:
    """Freeze base Qwen3 parameters and wrap target projections with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        if train_norms and ("norm" in name.lower()):
            for p in module.parameters(recurse=False):
                p.requires_grad_(True)


def fourier_phase_embed(phase: Tensor, dim: int, n_freqs: int = 16) -> Tensor:
    """Sinusoidal Fourier encoding of continuous phase coordinates in [0, 1]."""
    freqs = (2.0 ** torch.arange(n_freqs, device=phase.device, dtype=torch.float32)) * math.pi
    ang = phase.float().unsqueeze(-1) * freqs
    emb = torch.cat([phase.float().unsqueeze(-1), ang.sin(), ang.cos()], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb[..., :dim]


class Qwen3TokenizerAdapter:
    """Deterministic tokenizer + pruned embedding-ID mapper for Qwen3-0.6B-Base-en-zh-de."""

    def __init__(self, model_path: str | Path = DEFAULT_QWEN_PATH, max_length: int = 128):
        self.model_path = Path(model_path)
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), legacy=True)
        with (self.model_path / "map_ids.pkl").open("rb") as f:
            self.tok_to_emb: dict[int, int] = pickle.load(f)
        self.pad_emb_id = int(self.tok_to_emb[self.tokenizer.pad_token_id])
        self.eos_emb_id = int(self.tok_to_emb[self.tokenizer.eos_token_id])

    def encode_batch(
        self, texts: Sequence[str], device: torch.device | str = "cpu"
    ) -> tuple[Tensor, Tensor]:
        """Return (mapped_input_ids [B, L], attention_mask [B, L] bool)."""
        enc = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
            return_tensors="pt",
        )
        raw_ids = enc.input_ids
        flat = raw_ids.reshape(-1).tolist()
        mapped = torch.tensor(
            [self.tok_to_emb.get(int(tid), self.pad_emb_id) for tid in flat],
            dtype=torch.long,
        ).reshape_as(raw_ids)
        mask = enc.attention_mask.to(torch.bool)
        return mapped.to(device), mask.to(device)


class ElasticDurationField(nn.Module):
    """Per-token additive lexical-duration predictor + learned elastic phase coordinate generator.

    For each contextual text token state h_j in R^D and language embedding e_l:
      d_j = softplus(MLP([h_j, e_l])) >= 0  (measured in stride-2 motion tokens, i.e., 2 frames/unit)
      S_hat = softplus(b_l + MLP_pool(mean_h, e_l, log_L)) + sum_j m_j * d_j
    Normalized cumulative durations induce elastic semantic phase coordinates psi_j in [0, 1]
    concentrating motion attention on content words rather than punctuation or particles.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        *,
        num_langs: int = 3,
        lang_dim: int = 32,
        mlp_dim: int = 256,
        dropout: float = 0.15,
        min_tokens: int = 20,
        max_tokens: int = 200,
    ):
        super().__init__()
        self.min_tokens = int(min_tokens)
        self.max_tokens = int(max_tokens)
        self.lang_emb = nn.Embedding(num_langs, lang_dim)
        self.tok_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + lang_dim),
            nn.Linear(hidden_dim + lang_dim, mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1),
        )
        self.global_bias = nn.Sequential(
            nn.LayerNorm(hidden_dim + lang_dim + 1),
            nn.Linear(hidden_dim + lang_dim + 1, mlp_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim // 2, 1),
        )
        # Initialize token duration bias so average token starts around ~2.5 stride-2 tokens (5 frames)
        nn.init.constant_(self.tok_head[-1].bias, 2.0)
        nn.init.zeros_(self.global_bias[-1].weight)
        nn.init.zeros_(self.global_bias[-1].bias)

    def forward(
        self, h_text: Tensor, text_mask: Tensor, lang_ids: Tensor
    ) -> dict[str, Tensor]:
        """Predict per-token durations d [B, L], total token length s_pred [B], and phases psi [B, L]."""
        m = text_mask.to(torch.bool)
        mf = m.float()
        h = h_text.float()
        le = self.lang_emb(lang_ids.long())  # [B, lang_dim]
        le_exp = le.unsqueeze(1).expand(-1, h.shape[1], -1)

        tok_raw = self.tok_head(torch.cat([h, le_exp], dim=-1)).squeeze(-1)  # [B, L]
        tok_dur = F.softplus(tok_raw) * mf  # strictly >= 0 on valid tokens, 0 on pad

        denom = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_mean = (h * mf.unsqueeze(-1)).sum(dim=1) / denom
        log_len = torch.log1p(denom)
        bias = self.global_bias(torch.cat([h_mean, le, log_len], dim=-1)).squeeze(-1)

        total_dur = (tok_dur.sum(dim=1) + bias).clamp_min(float(self.min_tokens) * 0.5)

        # Elastic semantic phase coordinates psi_j in (0, 1) from normalized cumulative duration
        cum = tok_dur.cumsum(dim=1)
        tot_tok = tok_dur.sum(dim=1, keepdim=True).clamp_min(1e-4)
        psi = ((cum - 0.5 * tok_dur) / tot_tok).clamp(0.0, 1.0) * mf
        return {"tok_dur": tok_dur, "total_dur": total_dur, "psi": psi}

    def predict_frames(
        self, h_text: Tensor, text_mask: Tensor, lang_ids: Tensor, stride: int = 2
    ) -> tuple[Tensor, Tensor]:
        """Return (pred_frames [B] multiple of 4, elastic_phase psi [B, L])."""
        out = self.forward(h_text, text_mask, lang_ids)
        # Round to multiples of 2 stride-2 tokens (= 4 frames, matching SOKE/A4 unit length)
        units = torch.round(out["total_dur"] / 2.0).long().clamp(self.min_tokens // 2, self.max_tokens // 2)
        frames = units * (2 * int(stride))
        return frames, out["psi"]

    @staticmethod
    def compute_loss(
        out: dict[str, Tensor],
        target_tokens: Tensor,
        text_mask: Tensor,
        *,
        l1_weight: float = 0.05,
        log_weight: float = 1.0,
        sparsity_weight: float = 0.002,
    ) -> Tensor:
        """Combined log-space + linear-space SmoothL1 duration loss with mild token-duration L2 reg."""
        pred = out["total_dur"].float()
        tgt = target_tokens.float().clamp_min(4.0)
        loss_log = F.smooth_l1_loss(pred.clamp_min(1.0).log(), tgt.log(), beta=0.15)
        loss_lin = F.smooth_l1_loss(pred, tgt, beta=4.0)
        # Mild L2 on per-token durations discourages degenerate single-token spikes
        m = text_mask.float()
        tok_reg = ((out["tok_dur"].square() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).mean()
        return log_weight * loss_log + l1_weight * loss_lin + sparsity_weight * tok_reg


def _build_bidirectional_4d_mask(valid_mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Build explicit 4D additive bidirectional attention mask [B, 1, L, L] for Qwen3Model.

    In transformers>=4.50, passing a 4D float mask overrides causal masking so every valid token
    attends symmetrically to every other valid token with zero padding leakage.
    """
    bsz, seq = valid_mask.shape
    m = valid_mask.to(torch.bool)
    # Key mask [B, 1, 1, L] broadcast to [B, 1, L, L]; query pads still attend to valid keys safely
    # (and are zeroed/masked downstream) so softmax never sees an all -inf row!
    neg_inf = torch.finfo(dtype).min
    key_mask = torch.where(m[:, None, None, :], 0.0, neg_inf).to(dtype)
    return key_mask.expand(bsz, 1, seq, seq).contiguous()


class Qwen3BidirectionalSignBackbone(nn.Module):
    """Bidirectional LoRA-adapted Qwen3-0.6B backbone for VQ-free 3D Sign Language Production.

    Supports both real pretrained `Qwen3-0.6B-Base-en-zh-de` weights and tiny synthetic Qwen3Config
    for fast deterministic CPU unit testing.
    """

    def __init__(
        self,
        model_path: str | Path | None = DEFAULT_QWEN_PATH,
        *,
        qwen_config: Qwen3Config | None = None,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.05,
        latent_dim: int = 96,
        num_langs: int = 3,
        gradient_checkpointing: bool = False,
        base_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if qwen_config is not None:
            cfg = qwen_config
            self.qwen = Qwen3Model(cfg)
            self.pretrained_path = None
        else:
            assert model_path is not None
            p = Path(model_path)
            self.pretrained_path = str(p)
            cfg = Qwen3Config.from_pretrained(str(p))
            self.qwen = Qwen3Model(cfg)
            sd = torch.load(p / "pytorch_model.bin", map_location="cpu", weights_only=True)
            m_sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
            miss, unexp = self.qwen.load_state_dict(m_sd, strict=False)
            if miss or unexp:
                raise RuntimeError(f"Unexpected Qwen3 state_dict mismatch: miss={miss}, unexp={unexp}")
            self.qwen.to(dtype=base_dtype)

        self.hidden_dim = int(cfg.hidden_size)
        self.latent_dim = int(latent_dim)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)

        inject_qwen_lora(self.qwen, r=lora_r, alpha=lora_alpha, dropout=lora_dropout, train_norms=True)
        if gradient_checkpointing:
            self.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Modality + language + elastic phase embeddings
        self.lang_tok = nn.Embedding(num_langs, self.hidden_dim)
        self.motion_query_base = nn.Parameter(torch.randn(1, 1, self.hidden_dim) * 0.02)
        self.text_phase_proj = nn.Sequential(
            nn.Linear(33, self.hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 4, self.hidden_dim),
        )
        self.motion_phase_proj = nn.Sequential(
            nn.Linear(33, self.hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 4, self.hidden_dim),
        )
        # Zero-init phase residual on text so pretrained Qwen3 text representations start undisturbed
        nn.init.zeros_(self.text_phase_proj[-1].weight)
        nn.init.zeros_(self.text_phase_proj[-1].bias)

        # Elastic Lexical-Duration Field reading contextual Qwen3 text states
        self.duration_field = ElasticDurationField(
            hidden_dim=self.hidden_dim,
            num_langs=num_langs,
            min_tokens=20,
            max_tokens=200,
        )

        # Part-factored kinematic anchor head: Z_LLM -> mu_anchor [B, S, 96]
        self.anchor_norm = nn.LayerNorm(self.hidden_dim)
        self.anchor_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim // 2, d),
                )
                for d in PART_DIMS
            ]
        )

    def _base_dtype(self) -> torch.dtype:
        return self.qwen.embed_tokens.weight.dtype

    def encode_text_duration(
        self,
        input_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Pass 1 (fast text-only bidirectional pass): return (H_text [B, L, D], duration_out)."""
        dtype = self._base_dtype()
        bsz, seq_l = input_ids.shape
        tok_emb = self.qwen.embed_tokens(input_ids.long())
        lang_e = self.lang_tok(lang_ids.long()).to(dtype).unsqueeze(1)  # [B, 1, D]
        inp = torch.cat([lang_e, tok_emb], dim=1)
        m_full = torch.cat([torch.ones(bsz, 1, dtype=torch.bool, device=input_ids.device), text_mask.bool()], dim=1)
        mask4d = _build_bidirectional_4d_mask(m_full, dtype)
        pos_ids = (m_full.long().cumsum(dim=1) - 1).clamp_min(0)
        out = self.qwen(inputs_embeds=inp, attention_mask=mask4d, position_ids=pos_ids, use_cache=False)
        h_text = out.last_hidden_state[:, 1:, :]  # [B, L, D]
        dur_out = self.duration_field(h_text, text_mask, lang_ids)
        return h_text, dur_out

    def forward_states(
        self,
        input_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        motion_mask: Tensor,
        *,
        text_phase: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Pass 2 (single bidirectional Qwen3 pass): emit semantic world states Z_LLM & anchor mu.

        Args:
            input_ids:   [B, L] mapped Qwen3 embedding IDs
            text_mask:   [B, L] bool
            lang_ids:    [B] int64
            motion_mask: [B, S] bool (true valid motion token slots)
            text_phase:  Optional [B, L] elastic semantic phase coordinates psi_j in [0, 1]

        Returns dict with:
            ``z_llm``:     [B, S, D] contextual semantic-kinematic world states (FP32)
            ``mu_anchor``: [B, S, 96] part-factored continuous kinematic anchor (FP32)
        """
        dtype = self._base_dtype()
        dev = input_ids.device
        bsz, seq_l = input_ids.shape
        seq_s = motion_mask.shape[1]

        tok_emb = self.qwen.embed_tokens(input_ids.long())
        if text_phase is None:
            t_lens = text_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            text_phase = ((torch.arange(seq_l, device=dev, dtype=torch.float32)[None] + 0.5) / t_lens).clamp(0.0, 1.0)
        t_pe = self.text_phase_proj(fourier_phase_embed(text_phase, 33)).to(dtype)
        tok_emb = tok_emb + t_pe * text_mask.unsqueeze(-1).to(dtype)

        m_lens = motion_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        m_phase = ((torch.arange(seq_s, device=dev, dtype=torch.float32)[None] + 0.5) / m_lens).clamp(0.0, 1.0)
        m_pe = self.motion_phase_proj(fourier_phase_embed(m_phase, 33)).to(dtype)
        q_emb = self.motion_query_base.to(dtype).expand(bsz, seq_s, -1) + m_pe

        lang_e = self.lang_tok(lang_ids.long()).to(dtype).unsqueeze(1)
        inp = torch.cat([lang_e, tok_emb, q_emb], dim=1)  # [B, 1 + L + S, D]
        m_full = torch.cat(
            [torch.ones(bsz, 1, dtype=torch.bool, device=dev), text_mask.bool(), motion_mask.bool()],
            dim=1,
        )
        mask4d = _build_bidirectional_4d_mask(m_full, dtype)
        pos_ids = (m_full.long().cumsum(dim=1) - 1).clamp_min(0)

        out = self.qwen(inputs_embeds=inp, attention_mask=mask4d, position_ids=pos_ids, use_cache=False)
        z_llm = out.last_hidden_state[:, 1 + seq_l :, :].float()
        z_llm = z_llm * motion_mask.float().unsqueeze(-1)

        zn = self.anchor_norm(z_llm)
        mu = torch.cat([head(zn) for head in self.anchor_heads], dim=-1)
        mu = mu * motion_mask.float().unsqueeze(-1)
        return {"z_llm": z_llm, "mu_anchor": mu}

    def trainable_state_dict(self) -> dict[str, Tensor]:
        """Extract ONLY trainable parameters (LoRA, norms, phase/duration/anchor heads) for tiny checkpoints."""
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in trainable}

    def load_trainable_state_dict(self, state: dict[str, Tensor]) -> None:
        """Load trainable adapter/head weights on top of frozen pretrained Qwen3 base weights."""
        miss, unexp = self.load_state_dict(state, strict=False)
        if unexp:
            raise RuntimeError(f"Unexpected keys loading KineFlow-LLM adapter state: {unexp}")
        # Ensure all trainable parameters were restored
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        missing_trainable = trainable.intersection(miss)
        if missing_trainable:
            raise RuntimeError(f"Missing trainable parameters: {sorted(missing_trainable)[:10]}")
