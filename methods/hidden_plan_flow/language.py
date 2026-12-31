"""Around the language model: tokenizer, sentence length, smooth noise, 3D feedback, step schedule.

Taken unchanged from methods/chereme_anchor_flow/flow_llm.py (V23); only what is used here was kept.
"""

from __future__ import annotations

import hashlib
import math
import pickle
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoTokenizer

from .geometry import extract_chereme_state, matrix_to_rot6d

DEFAULT_QWEN_PATH = "third_party/MaDiS/deps/Qwen3-0.6B-Base-en-zh-de"
PROPRIO_DIM = 124  # body(36)+landmarks(21)+palm6d(12)+key6_lh(18)+key6_rh(18)+wrist_vel(6)+face(13)


def make_proprio_feedback_fn(codec, scale, fk) -> Callable[[Tensor, Tensor], Tensor]:
    """Build closed-loop 3D Proprioceptive Chereme Feedback extractor (CL-PCF).

    At ODE steps k >= 1, decodes the previous clean estimate x1_hat -> KinemaSMPLX FK at one
    representative frame per motion token (124-D normalized 3D body, landmarks, full-SO(3) palm,
    canonical handshape, wrist velocity, and face) so Qwen3 observes and corrects its own 3D
    kinematic errors (floating idle arms, wrist-to-face offsets, palm flips) mid-trajectory!
    """
    key6 = [4, 5, 8, 12, 16, 20]

    @torch.no_grad()
    def _extract(x1_hat: Tensor, tok_mask: Tensor) -> Tensor:
        pm = tok_mask.to(torch.bool)
        dec = codec.decode(scale.inverse(x1_hat.detach().float(), pm), pm, fk)
        stride = int(codec.stride)
        off = stride // 2
        r_m = dec.rot41.float()[:, off::stride]
        e_m = dec.expr.float()[:, off::stride]
        f_m = dec.pose_133.float()[:, off::stride, 120:133]
        bsz, m_len = r_m.shape[:2]
        j76, lh21, rh21 = fk.forward_from_rotmats(r_m.reshape(-1, 41, 3, 3), e_m.reshape(-1, 10), chunk=2048)
        st = extract_chereme_state(
            j76.view(bsz, m_len, 76, 3),
            lh21.view(bsz, m_len, 21, 3),
            rh21.view(bsz, m_len, 21, 3),
            face_norm=f_m,
            frame_mask=pm,
        )
        wr_neck = st["landmarks"][:, :, 2:4, :]  # [B, M, 2, 3]
        w_vel = torch.zeros_like(wr_neck)
        if m_len > 1:
            w_vel[:, 1:] = wr_neck[:, 1:] - wr_neck[:, :-1]
        feat = torch.cat(
            [
                st["body"].flatten(-2) / 0.25,
                st["landmarks"].flatten(-2) / 0.25,
                matrix_to_rot6d(st["palm_rot"]).flatten(-2),
                st["lhand_c"][:, :, key6, :].flatten(-2) / 0.05,
                st["rhand_c"][:, :, key6, :].flatten(-2) / 0.05,
                w_vel.flatten(-2) / 0.05,
                st["face"],
            ],
            dim=-1,
        )  # [B, M, 124]
        return feat * pm.float().unsqueeze(-1)

    return _extract


# 6-step Text-First Gentle Anchor-Led Coarse-to-Fine Schedule:
# Step 0 is 100% text-grounded; steps 1-4 gently lead coarse sign anchors ahead of mid/fine patches
# without creating a clean-neighbor text-bypass shortcut during training!
STAGGERED_SCHEDULE_6: tuple[tuple[float, float, float], ...] = (
    (0.00, 0.00, 0.00),
    (0.35, 0.22, 0.16),
    (0.65, 0.48, 0.36),
    (0.85, 0.74, 0.64),
    (0.95, 0.90, 0.85),
    (0.98, 0.97, 0.95),
    (1.00, 1.00, 1.00),
)


def stable_seed(key: str, base_seed: int = 0, draw: int = 0) -> int:
    h = hashlib.blake2b(f"{key}:{base_seed}:{draw}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


def timestep_embed(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def token_scale_ids(m_len: int, device: torch.device) -> Tensor:
    """Return scale index in {0: anchor (m%4==0), 1: mid (m%4==2), 2: fine (m%2==1)} for positions 0..m_len-1."""
    pos = torch.arange(m_len, device=device, dtype=torch.long)
    scales = torch.full((m_len,), 2, device=device, dtype=torch.long)
    scales[(pos % 4) == 2] = 1
    scales[(pos % 4) == 0] = 0
    return scales


def sample_smooth_gp_noise(
    shape: tuple[int, int, int],
    *,
    device: torch.device | str,
    ell: float = 1.15,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Unit-marginal-variance temporally-smooth GP noise [B, M, D] via exact L2-normalized RBF conv."""
    bsz, m_len, dim = shape
    white = torch.randn((bsz, m_len, dim), device=device, dtype=torch.float32, generator=generator)
    if m_len <= 1 or float(ell) <= 0.0:
        return white
    rad = max(1, int(math.ceil(3.0 * float(ell))))
    offs = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (offs / float(ell)).square())
    kern = kern / kern.square().sum().sqrt().clamp_min(1e-6)
    x = white.transpose(1, 2)
    x_pad = F.pad(x, (rad, rad), mode="reflect" if m_len > rad else "replicate")
    w = kern.view(1, 1, -1).expand(dim, 1, -1)
    return F.conv1d(x_pad, w, groups=dim).transpose(1, 2)


def sample_staggered_training_times(
    bsz: int,
    m_len: int,
    device: torch.device,
    *,
    uniform_only: bool = False,
    logit_normal: bool = False,
) -> Tensor:
    """Sample per-token training progress t_mat [B, M] with ZERO clean-neighbor text-bypass.

    When `logit_normal=True` (True Velocity-Matching Rectified Flow, SD3/Flux style):
      - Base time t ~ sigmoid(N(0, 1)) clamped to [0.005, 0.995] (NO t=0 mean-collapse spike!)
      - 65% uniform clip-level flow + 35% gentle anchor-led staggering (+0.12 anchor, 0 mid, -0.08 fine).
    When `logit_normal=False` (legacy x1-prediction):
      - 40% t=0.0 + 40% uniform U(0, 0.96) + 20% gentle anchor-led staggered flow.
    """
    if logit_normal:
        t_base = torch.sigmoid(torch.randn((bsz, 1), device=device, dtype=torch.float32)).clamp(0.005, 0.995)
        if uniform_only:
            return t_base.expand(bsz, m_len)
        scales = token_scale_ids(m_len, device)
        offs = torch.tensor([0.12, 0.0, -0.08], device=device, dtype=torch.float32)
        t_stag = (t_base + offs[scales].unsqueeze(0)).clamp(0.005, 0.995)
        use_stag = torch.rand((bsz, 1), device=device) < 0.35
        return torch.where(use_stag, t_stag, t_base.expand(bsz, m_len))

    if uniform_only:
        t_u = torch.rand((bsz, 1), device=device) * 0.96
        zero = torch.rand((bsz, 1), device=device) < 0.35
        return torch.where(zero, torch.zeros_like(t_u), t_u).expand(bsz, m_len)

    scales = token_scale_ids(m_len, device)  # [M] in {0, 1, 2}
    scale_mult = torch.tensor([1.0, 0.75, 0.58], device=device, dtype=torch.float32)

    # 1. Pure t = 0.0 text-only grounding (40%)
    t_zero = torch.zeros((bsz, m_len), device=device, dtype=torch.float32)

    # 2. Uniform clip-level flow (40%)
    t_unif = (torch.rand((bsz, 1), device=device) * 0.96).expand(bsz, m_len)

    # 3. Gentle anchor-led staggered flow (20%)
    t_base = torch.rand((bsz, 1), device=device) * 0.88
    t_stag = (t_base * scale_mult[scales].unsqueeze(0)).clamp(0.0, 0.96)

    mode = torch.rand((bsz, 1), device=device)
    return torch.where(mode < 0.40, t_zero, torch.where(mode < 0.80, t_unif, t_stag))


def build_bidirectional_4d_mask(valid_mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Explicit 4D additive bidirectional mask [B, 1, L, L] with safe fallback for padded query rows."""
    m = valid_mask.to(torch.bool)
    neg = torch.finfo(dtype).min
    allow = m[:, None, :, None] & m[:, None, None, :]
    # Ensure padded query rows have col 0 finite so softmax never produces NaNs (outputs are masked out anyway)
    pad_q = ~m
    if pad_q.any():
        allow = allow.clone()
        allow[:, :, :, 0] = allow[:, :, :, 0] | pad_q[:, None, :]
    return torch.where(allow, torch.zeros((), device=valid_mask.device, dtype=dtype), torch.full((), neg, device=valid_mask.device, dtype=dtype))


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

    def encode_batch(self, texts: Sequence[str], device: torch.device | str = "cpu") -> tuple[Tensor, Tensor]:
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
        return mapped.to(device), enc.attention_mask.to(dtype=torch.bool, device=device)


class CalibratedDurationField(nn.Module):
    """Non-regressive lexical duration predictor (stride-4 tokens M in [10, 100] = 40..400 frames).

    Eliminates short-clip (+24%) & long-clip (-18%) regression-to-mean via zero-floor lexical
    token durations, attention-pooled prosodic calibration, and batch std-ratio matching.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        *,
        num_langs: int = 3,
        lang_dim: int = 32,
        mlp_dim: int = 256,
        dropout: float = 0.15,
        min_units: int = 10,
        max_units: int = 100,
    ):
        super().__init__()
        self.min_units = int(min_units)
        self.max_units = int(max_units)
        self.lang_emb = nn.Embedding(num_langs, lang_dim)
        self.tok_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + lang_dim),
            nn.Linear(hidden_dim + lang_dim, mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1),
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.global_bias = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + lang_dim + 1),
            nn.Linear(hidden_dim * 2 + lang_dim + 1, mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1),
        )
        # Mild positive init (softplus(0.8)=1.17 tokens/subword) starts near natural length without hard floor!
        nn.init.constant_(self.tok_head[-1].bias, 0.8)
        nn.init.zeros_(self.global_bias[-1].weight)
        nn.init.zeros_(self.global_bias[-1].bias)

    def forward(self, h_text: Tensor, text_mask: Tensor, lang_ids: Tensor) -> dict[str, Tensor]:
        m = text_mask.to(torch.bool)
        mf = m.float()
        h = h_text.float()
        le = self.lang_emb(lang_ids.long())
        le_exp = le.unsqueeze(1).expand(-1, h.shape[1], -1)

        tok_dur = F.softplus(self.tok_head(torch.cat([h, le_exp], dim=-1)).squeeze(-1)) * mf
        denom = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_mean = (h * mf.unsqueeze(-1)).sum(dim=1) / denom
        scores = self.attn_score(h).squeeze(-1).masked_fill(~m, -1e9)
        w_attn = F.softmax(scores, dim=-1).unsqueeze(-1)
        h_attn = (h * w_attn).sum(dim=1)
        log_len = torch.log1p(denom)
        bias = self.global_bias(torch.cat([h_mean, h_attn, le, log_len], dim=-1)).squeeze(-1)

        total_units = (tok_dur.sum(dim=1) + bias).clamp(float(self.min_units) * 0.5, float(self.max_units) * 1.15)
        return {"tok_dur": tok_dur, "total_units": total_units}

    def predict_units(self, h_text: Tensor, text_mask: Tensor, lang_ids: Tensor) -> Tensor:
        out = self.forward(h_text, text_mask, lang_ids)
        return torch.round(out["total_units"]).long().clamp(self.min_units, self.max_units)

    @staticmethod
    def compute_loss(out: dict[str, Tensor], target_units: Tensor, text_mask: Tensor) -> Tensor:
        pred = out["total_units"].float()
        tgt = target_units.float().clamp_min(4.0)
        l_log = F.smooth_l1_loss(pred.clamp_min(1.0).log(), tgt.log(), beta=0.12)
        l_lin = F.smooth_l1_loss(pred, tgt, beta=2.5)
        # Non-regressive batch variance-matching prevents short->long & long->short mean collapse!
        if pred.numel() >= 4 and tgt.std(unbiased=False) > 0.5:
            p_std = pred.std(unbiased=False).clamp_min(0.25)
            t_std = tgt.std(unbiased=False).clamp_min(0.25)
            l_var = F.smooth_l1_loss((p_std / t_std).log(), pred.new_zeros(()), beta=0.10)
        else:
            l_var = pred.new_zeros(())
        m = text_mask.float()
        tok_reg = ((out["tok_dur"].square() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).mean()
        return l_log + 0.15 * l_lin + 0.40 * l_var + 0.001 * tok_reg
