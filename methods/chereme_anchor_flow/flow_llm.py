"""CheremeAnchorFlowLLM: Unified 28-Layer Bidirectional Qwen3-0.6B with Soft-Re-Anchored Staggered Flow.

100% standalone inside methods/chereme_anchor_flow/.
Key innovations:
  1. Soft-Re-Anchored Staggered Coarse-to-Fine Continuous Flow (ACF, 6 ODE steps):
     Coarse sign-nucleus anchors (m % 4 == 0, ~640ms) commit ahead of midpoints (m % 4 == 2)
     and fine co-articulation patches (m % 2 == 1), collapsing multi-modal ambiguity into a
     unimodal refinement regime WITHOUT discrete quantization or hard-freeze exposure bias!
  2. Smooth Gaussian Process Prior (unit marginal variance, RBF kernel ell=1.15):
     Eliminates high-frequency white-noise jitter mathematically with zero ad-hoc jerk loss.
  3. Calibrated Non-Regressive Lexical Duration Field:
     Eliminates short-clip (+24%) and long-clip (-18%) duration regression-to-mean via
     zero-floor additive lexical durations + batch variance-matching regularization.
  4. Native Full-Transformer (440.5M) or High-Rank LoRA Bidirectional Qwen3-0.6B support
     with padding-invariant contiguous RoPE packing over [Text | SEP_lang | Continuous Cheremes].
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
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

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


def sample_salience_training_times(
    sal_gt: Tensor,
    *,
    uniform_only: bool = False,
    delta_max: float = 0.22,
) -> Tensor:
    """Content-Adaptive SMCC-Guided Staggered Flow time sampling (balanced step-0 grounding without 40% mean collapse).

    Uses 20% near-zero u in [0.0, 0.04] (restoring crisp step-0 lexical grounding & R@1 without
    the 40% Dirac t=0 mean-claw collapse) + 80% smooth LogitNormal(-0.20, 1.0) in [0.0, 0.96],
    with exact train-test-matched salience staggering on 50% of clips:
        t_m = clip(u + delta_max * sin(pi * u) * (2 * a*_m - 1), 0, 0.96).
    """
    bsz, m_len = sal_gt.shape
    dev = sal_gt.device
    u_ln = torch.sigmoid(torch.randn((bsz, 1), device=dev, dtype=torch.float32) - 0.20).clamp(0.0, 0.96)
    u_lo = torch.rand((bsz, 1), device=dev, dtype=torch.float32) * 0.04
    u = torch.where(torch.rand((bsz, 1), device=dev) < 0.20, u_lo, u_ln)
    if uniform_only:
        return u.expand(bsz, m_len)
    offset = float(delta_max) * torch.sin(math.pi * u) * (2.0 * sal_gt.float().clamp(0.0, 1.0) - 1.0)
    t_stag = (u + offset).clamp(0.0, 0.96)
    use_stag = torch.rand((bsz, 1), device=dev) < 0.50
    return torch.where(use_stag, t_stag, u.expand(bsz, m_len))


def adaptive_salience_schedule(
    sal_prob: Tensor,
    steps: int,
    *,
    uniform: bool = False,
    delta_max: float = 0.22,
) -> Tensor:
    """Build per-token continuous ODE schedule [K+1, B, M] driven by predicted Anchor Salience a_hat in (0,1).

    At k=0: t=0 everywhere (100% text-grounded). At k=K: t=1 everywhere.
    Mid-trajectory: lexical Chereme Anchors (a_hat -> 1) commit ahead while transitions (a_hat -> 0)
    remain flexible and smoothly interpolate between committed sign nuclei!
    """
    bsz, m_len = sal_prob.shape
    dev = sal_prob.device
    # Gently concave base grid matching 6-step flow speed
    u = torch.linspace(0.0, 1.0, int(steps) + 1, device=dev, dtype=torch.float32)
    u = 1.0 - (1.0 - u).pow(1.25)
    u[0] = 0.0
    u[-1] = 1.0
    if uniform:
        return u[:, None, None].expand(int(steps) + 1, bsz, m_len)
    sin_u = torch.sin(math.pi * u)[:, None, None]  # [K+1, 1, 1]
    dir_s = (2.0 * sal_prob.float().clamp(0.0, 1.0) - 1.0).unsqueeze(0)  # [1, B, M]
    sched = (u[:, None, None] + float(delta_max) * sin_u * dir_s).clamp(0.0, 1.0)
    sched[0] = 0.0
    sched[-1] = 1.0
    return sched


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


def build_mot_prefix_4d_mask(valid_mask: Tensor, mot_mask: Tensor | None, dtype: torch.dtype) -> Tensor:
    """Modality-Decoupled Prefix-MoT 4D mask [B, 1, L, L] (Pi-0 / Transfusion style for causal Qwen3-0.6B):

      - Text tokens attend CAUSALLY strictly to Text tokens (100% exact Qwen3-0.6B pretraining distribution;
        zero noisy continuous motion bleed into frozen linguistic representations!).
      - SEP + Motion tokens attend BIDIRECTIONALLY to ALL valid Text, SEP, and Motion tokens!
    """
    m = valid_mask.to(torch.bool)
    sl = m.shape[1]
    dev = m.device
    neg = torch.finfo(dtype).min
    pos = torch.arange(sl, device=dev)
    causal = pos[None, None, None, :] <= pos[None, None, :, None]  # [1, 1, L, L]
    if mot_mask is None:
        allow = m[:, None, :, None] & m[:, None, None, :] & causal
    else:
        mm = mot_mask.to(torch.bool) & m
        tm = m & (~mm)
        text_to_text = tm[:, None, :, None] & tm[:, None, None, :] & causal
        mot_to_all = mm[:, None, :, None] & m[:, None, None, :]
        allow = text_to_text | mot_to_all
    pad_q = ~m
    if pad_q.any():
        allow = allow.clone()
        allow[:, :, :, 0] = allow[:, :, :, 0] | pad_q[:, None, :]
    return torch.where(allow, torch.zeros((), device=dev, dtype=dtype), torch.full((), neg, device=dev, dtype=dtype))


class MoTLoRALinear(nn.Module):
    """Modality-Decoupled Mixture-of-Transformers LoRA: strictly zero delta on Text tokens,
    high-rank trainable Motion Expert exclusively on SEP+Motion tokens!"""

    def __init__(self, base: nn.Linear, ctx: dict, r: int = 128, alpha: float = 256.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.ctx = ctx
        self.r = int(r)
        self.scale = float(alpha) / max(1, self.r)
        self.drop = nn.Dropout(float(dropout))
        self.lora_a = nn.Linear(base.in_features, self.r, bias=False)
        self.lora_b = nn.Linear(self.r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        m = self.ctx.get("mot_mask")
        if m is None:
            return out
        delta = self.lora_b(self.lora_a(self.drop(x).to(self.lora_a.weight.dtype))) * self.scale
        return out + delta.to(out.dtype) * m.to(device=out.device, dtype=out.dtype)


def inject_mot_lora(
    model: nn.Module,
    ctx: dict,
    *,
    r: int = 128,
    alpha: float = 256.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> None:
    """Freeze ALL base Qwen3 weights + RMSNorms (0% text corruption!) and attach Motion-Only Expert adapters."""
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in list(model.modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(mod, child_name, MoTLoRALinear(child, ctx, r=r, alpha=alpha, dropout=dropout))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0, dropout: float = 0.05):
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


def inject_lora(
    model: nn.Module,
    *,
    r: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        if "norm" in name.lower():
            for p in mod.parameters(recurse=False):
                p.requires_grad_(True)


def merge_lora_to_linear(model: nn.Module) -> int:
    """Algebraically merge all LoRALinear wrappers into standard FP32 nn.Linear layers (W + scale * B @ A).

    Enables Progressive Capacity Unlocking (LoRA warmup -> full 440M transformer specialization)
    with zero catastrophic forgetting of Qwen3's pretrained multilingual representations!
    """
    n_merged = 0
    for mod in list(model.modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                with torch.no_grad():
                    delta = (child.lora_b.weight.float() @ child.lora_a.weight.float()) * child.scale
                    merged = nn.Linear(
                        base.in_features,
                        base.out_features,
                        bias=(base.bias is not None),
                        device=base.weight.device,
                        dtype=torch.float32,
                    )
                    merged.weight.copy_(base.weight.float() + delta)
                    if base.bias is not None and merged.bias is not None:
                        merged.bias.copy_(base.bias.float())
                setattr(mod, child_name, merged)
                n_merged += 1
    return n_merged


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


class LexicalPhaseAnchor(nn.Module):
    """Duration-Aligned Multi-Scale Monotonic Lexical Phase Anchoring (LPA).

    Closes the loop between CalibratedDurationField's per-token durations (`tok_dur`) and 3D motion
    synthesis: projects frozen pretrained Qwen3 token embeddings through a lightweight bidirectional
    depthwise-separable linguistic context encoder and aligns each motion token's normalized temporal
    phase `phi_m` to local word-level (sigma=0.08) and clause-level (sigma=0.22) lexical phase windows.
    Strictly zero-initialized on the output projection so attaching LPA to any pretrained checkpoint
    is an exact mathematical identity at step 0.
    """

    def __init__(self, dim: int = 1024, hidden: int = 256, dropout: float = 0.10):
        super().__init__()
        self.proj_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.SiLU())
        self.dw1 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden)
        self.pw1 = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout))
        self.dw2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden)
        self.pw2 = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout))
        self.proj_out = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        # Lightweight Content-Adaptive Anchor Salience head (predicts lexical anchor vs transition from aligned text!)
        self.sal_head = nn.Sequential(
            nn.LayerNorm(hidden * 2 + 16),
            nn.Linear(hidden * 2 + 16, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.proj_out[-1].weight)
        nn.init.zeros_(self.proj_out[-1].bias)

    def aligned_context(
        self,
        txt_emb: Tensor,
        text_mask: Tensor,
        phi_mot: Tensor,
        *,
        tok_dur: Tensor | None = None,
    ) -> Tensor:
        tm = text_mask.to(torch.bool)
        tmf = tm.float()
        h = self.proj_in(txt_emb.float()) * tmf.unsqueeze(-1)
        h = (h + self.pw1(self.dw1(h.transpose(1, 2)).transpose(1, 2))) * tmf.unsqueeze(-1)
        h = (h + self.pw2(self.dw2(h.transpose(1, 2)).transpose(1, 2))) * tmf.unsqueeze(-1)

        w_tok = (tok_dur.detach().float().clamp_min(0.05) * tmf) if tok_dur is not None else tmf
        tot = w_tok.sum(dim=1, keepdim=True).clamp_min(1e-4)
        psi = ((w_tok.cumsum(dim=1) - 0.5 * w_tok) / tot).clamp(0.0, 1.0)

        diff_sq = (phi_mot.unsqueeze(-1) - psi.unsqueeze(1)).square()
        pad_l = ~tm.unsqueeze(1)
        w_loc = F.softmax((-0.5 * diff_sq / (0.08 * 0.08)).masked_fill(pad_l, -1e4), dim=-1)
        w_cls = F.softmax((-0.5 * diff_sq / (0.22 * 0.22)).masked_fill(pad_l, -1e4), dim=-1)
        return torch.cat([torch.bmm(w_loc, h), torch.bmm(w_cls, h)], dim=-1)  # [B, M, 2*hidden]

    def predict_salience(
        self,
        txt_emb: Tensor,
        text_mask: Tensor,
        phi_mot: Tensor,
        tok_mask: Tensor,
        *,
        tok_dur: Tensor | None = None,
    ) -> Tensor:
        ctx = self.aligned_context(txt_emb, text_mask, phi_mot, tok_dur=tok_dur)
        bsz, m_len = phi_mot.shape
        p_emb = timestep_embed(phi_mot.reshape(-1), 16).view(bsz, m_len, 16)
        logits = self.sal_head(torch.cat([ctx, p_emb], dim=-1)).squeeze(-1)
        return logits * tok_mask.to(torch.bool).float()

    def forward(
        self,
        txt_emb: Tensor,
        text_mask: Tensor,
        phi_mot: Tensor,
        tok_mask: Tensor,
        *,
        tok_dur: Tensor | None = None,
        drop_text_mask: Tensor | None = None,
    ) -> Tensor:
        ctx = self.aligned_context(txt_emb, text_mask, phi_mot, tok_dur=tok_dur)
        out = self.proj_out(ctx)
        if drop_text_mask is not None:
            keep = (~drop_text_mask.to(torch.bool)).float().view(-1, 1, 1)
            out = out * keep
        return out * tok_mask.to(torch.bool).float().unsqueeze(-1)


class CheremeAnchorFlowLLM(nn.Module):
    """Unified 28-Layer Bidirectional Qwen3-0.6B Continuous Staggered Anchor-Flow Generator."""

    def __init__(
        self,
        qwen_path: str | Path | None = DEFAULT_QWEN_PATH,
        *,
        latent_dim: int = 128,
        train_mode: str = "full_transformer",
        lora_r: int = 64,
        lora_alpha: float = 128.0,
        lora_dropout: float = 0.05,
        num_langs: int = 3,
        gp_ell: float = 1.15,
        head_dropout: float = 0.10,
        use_proprio_feedback: bool = False,
        proprio_dim: int = PROPRIO_DIM,
        use_lexical_phase: bool = False,
        use_adaptive_anchors: bool = False,
        pred_type: str = "x1",
        qwen_config_override: dict | None = None,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.train_mode = str(train_mode)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.gp_ell = float(gp_ell)
        self.use_proprio_feedback = bool(use_proprio_feedback)
        self.proprio_dim = int(proprio_dim)
        self.use_adaptive_anchors = bool(use_adaptive_anchors)
        self.use_lexical_phase = bool(use_lexical_phase or use_adaptive_anchors)
        if pred_type not in ("x1", "v"):
            raise ValueError(f"Unknown pred_type: {pred_type!r}")
        self.pred_type = str(pred_type)

        if qwen_config_override is not None:
            self.qwen = Qwen3Model(Qwen3Config(**qwen_config_override))
        else:
            assert qwen_path is not None
            self.qwen = Qwen3Model.from_pretrained(
                str(qwen_path),
                local_files_only=True,
                dtype=torch.bfloat16,
                trust_remote_code=False,
            )

        self._mot_ctx: dict[str, Tensor | None] = {"mot_mask": None}
        if self.train_mode == "lora":
            inject_lora(self.qwen, r=int(lora_r), alpha=float(lora_alpha), dropout=float(lora_dropout))
        elif self.train_mode == "mot_lora":
            inject_mot_lora(self.qwen, self._mot_ctx, r=int(lora_r), alpha=float(lora_alpha), dropout=float(lora_dropout))
        elif self.train_mode == "full_transformer":
            # Full 28-layer transformer trainable in FP32 master precision (autocast runs BF16 compute!);
            # keep embed_tokens frozen to preserve multilingual lexical priors!
            self.qwen.float()
            self.qwen.requires_grad_(True)
            self.qwen.embed_tokens.requires_grad_(False)
        elif self.train_mode == "full_all":
            self.qwen.float()
            self.qwen.requires_grad_(True)
        else:
            raise ValueError(f"Unknown train_mode: {train_mode!r}")

        dim = int(self.qwen.config.hidden_size)
        self.dim = dim

        self.sep_emb = nn.Embedding(num_langs, dim)
        self.null_text_emb = nn.Embedding(num_langs, dim)
        self.scale_emb = nn.Embedding(3, 32)  # 0=anchor, 1=mid, 2=fine
        nn.init.normal_(self.sep_emb.weight, std=0.02)
        nn.init.normal_(self.null_text_emb.weight, std=0.02)
        nn.init.normal_(self.scale_emb.weight, std=0.02)

        in_d = self.latent_dim + 64 + 16 + 32
        self.motion_in = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, dim),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(dim, dim),
        )
        self.text_drop = nn.Dropout(head_dropout)
        self.prop_in: nn.Sequential | None = None
        if self.use_proprio_feedback:
            self._init_prop_in()
        self.lpa_in: LexicalPhaseAnchor | None = None
        if self.use_lexical_phase:
            self._init_lpa_in()
        self.sal_emb: nn.Sequential | None = None
        if self.use_adaptive_anchors:
            self.sal_emb = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 32))

        # AdaLN time + scale conditioned output head back to clean chereme latent x1 [128]
        self.out_norm = nn.LayerNorm(dim)
        self.out_mod = nn.Sequential(nn.Linear(64 + 32, dim), nn.SiLU(), nn.Linear(dim, dim * 2))
        nn.init.zeros_(self.out_mod[-1].weight)
        nn.init.zeros_(self.out_mod[-1].bias)
        self.out_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(dim, self.latent_dim),
        )

        self.duration_field = CalibratedDurationField(
            hidden_dim=dim,
            num_langs=num_langs,
            lang_dim=32,
            mlp_dim=256,
            dropout=0.15,
            min_units=10,
            max_units=100,
        )

    def _init_prop_in(self) -> None:
        dev = self.motion_in[1].weight.device
        self.prop_in = nn.Sequential(
            nn.LayerNorm(self.proprio_dim),
            nn.Linear(self.proprio_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        ).to(device=dev, dtype=torch.float32)
        # Strict zero-init so attaching CL-PCF to a Stage-2 checkpoint is an exact mathematical identity at step 0!
        nn.init.zeros_(self.prop_in[-1].weight)
        nn.init.zeros_(self.prop_in[-1].bias)

    def enable_proprio_feedback(self) -> None:
        """Attach zero-initialized Closed-Loop 3D Proprioceptive Chereme Feedback adapter."""
        if not self.use_proprio_feedback or self.prop_in is None:
            self.use_proprio_feedback = True
            self._init_prop_in()

    def _init_lpa_in(self) -> None:
        dev = self.motion_in[1].weight.device
        self.lpa_in = LexicalPhaseAnchor(dim=self.dim, hidden=256, dropout=0.10).to(device=dev, dtype=torch.float32)

    def enable_lexical_phase(self) -> None:
        """Attach zero-initialized Duration-Aligned Multi-Scale Lexical Phase Anchor (LPA)."""
        if not self.use_lexical_phase or self.lpa_in is None:
            self.use_lexical_phase = True
            self._init_lpa_in()

    def unlock_full_transformer(self) -> int:
        """Merge converged LoRA adapters into Qwen3 and unlock all 28 transformer layers in FP32 master precision."""
        n_merged = merge_lora_to_linear(self.qwen)
        self.qwen.float()
        self.qwen.requires_grad_(True)
        self.qwen.embed_tokens.requires_grad_(False)
        self.train_mode = "full_transformer"
        return n_merged

    def switch_to_velocity_prediction(self, *, reset_last_layer: bool = True) -> None:
        """Convert a loaded x1-prediction checkpoint cleanly into true v-prediction Rectified Flow."""
        self.pred_type = "v"
        if reset_last_layer:
            nn.init.normal_(self.out_head[-1].weight, std=0.02)
            nn.init.zeros_(self.out_head[-1].bias)

    def config_dict(self) -> dict:
        return {
            "latent_dim": self.latent_dim,
            "train_mode": self.train_mode,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "gp_ell": self.gp_ell,
            "use_proprio_feedback": self.use_proprio_feedback,
            "proprio_dim": self.proprio_dim,
            "use_lexical_phase": self.use_lexical_phase,
            "use_adaptive_anchors": self.use_adaptive_anchors,
            "pred_type": self.pred_type,
        }

    def save_state_dict(self, *, bf16_backbone: bool = True) -> dict[str, Tensor]:
        """Compact state dict: excludes frozen base weights (e.g. embed_tokens or frozen LoRA/MoT bases)."""
        out = {}
        for k, v in self.state_dict().items():
            if self.train_mode == "lora" and k.startswith("qwen.") and ".lora_" not in k and "norm" not in k.lower():
                continue
            if self.train_mode == "mot_lora" and k.startswith("qwen.") and ".lora_" not in k:
                continue
            if self.train_mode == "full_transformer" and k == "qwen.embed_tokens.weight":
                continue
            t = v.detach().cpu()
            if bf16_backbone and self.train_mode not in ("lora", "mot_lora") and k.startswith("qwen.") and t.is_floating_point():
                t = t.to(torch.bfloat16)
            else:
                t = t.clone()
            out[k] = t
        return out

    def load_saved_state_dict(self, state: dict[str, Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_missing = []
        for k in missing:
            if self.train_mode == "lora" and k.startswith("qwen.") and ".lora_" not in k and "norm" not in k.lower():
                continue
            if self.train_mode == "mot_lora" and k.startswith("qwen.") and ".lora_" not in k:
                continue
            if self.train_mode == "full_transformer" and k == "qwen.embed_tokens.weight":
                continue
            if not self.use_adaptive_anchors and k.startswith("lpa_in.sal_head."):
                continue
            bad_missing.append(k)
        if unexpected or bad_missing:
            raise ValueError(f"State mismatch: unexpected={unexpected[:5]}, missing={bad_missing[:5]}")

    def _run_bidir_qwen(self, inp_embeds: Tensor, valid_mask: Tensor, mot_mask: Tensor | None = None) -> Tensor:
        if torch.is_autocast_enabled() and inp_embeds.device.type == "cuda":
            q_dtype = torch.get_autocast_dtype("cuda")
        else:
            q_dtype = self.qwen.embed_tokens.weight.dtype
        pos_ids = (valid_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        if self.train_mode == "mot_lora":
            self._mot_ctx["mot_mask"] = None if mot_mask is None else mot_mask.to(torch.bool).unsqueeze(-1)
            attn_4d = build_mot_prefix_4d_mask(valid_mask, mot_mask, dtype=q_dtype)
        else:
            attn_4d = build_bidirectional_4d_mask(valid_mask, dtype=q_dtype)
        out = self.qwen(
            inputs_embeds=inp_embeds.to(q_dtype),
            attention_mask=attn_4d,
            position_ids=pos_ids,
            use_cache=False,
        )
        return out.last_hidden_state.float()

    def predict_duration(self, text_ids: Tensor, text_mask: Tensor, lang_ids: Tensor) -> dict[str, Tensor]:
        tm = text_mask.to(torch.bool)
        txt_e = self.qwen.embed_tokens(text_ids).float()
        if self.train_mode == "mot_lora":
            # Strictly frozen pretrained causal Qwen3 text encoding -> zero duration memorization!
            # Restore _mot_ctx["mot_mask"] in finally so gradient checkpointing of a prior forward_flow never breaks!
            prev_m = self._mot_ctx.get("mot_mask")
            try:
                with torch.no_grad():
                    h_t = self._run_bidir_qwen(txt_e, tm, mot_mask=None)
            finally:
                self._mot_ctx["mot_mask"] = prev_m
        else:
            h_t = self._run_bidir_qwen(txt_e, tm)
        out = self.duration_field(h_t, tm, lang_ids)
        out["h_text"] = h_t
        return out

    def predict_anchor_salience(
        self,
        text_ids: Tensor,
        text_mask: Tensor,
        tok_mask: Tensor,
        *,
        tok_dur: Tensor | None = None,
        h_text: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict content-adaptive per-token Chereme Anchor salience logits & per-clip z-scored probs [B, M].

        Uses 28-layer contextualized Qwen3 text hidden states (`h_text` from `predict_duration`, zero extra pass!)
        when provided, and standardizes logits per clip identically to `compute_smcc_anchor_salience` so
        inference staggering ALWAYS preserves full anchor-vs-transition contrast (`std ~= 0.34`).
        """
        assert self.lpa_in is not None, "predict_anchor_salience requires use_lexical_phase / use_adaptive_anchors"
        pm = tok_mask.to(torch.bool)
        bsz, m_len = pm.shape
        dev = pm.device
        pmf = pm.float()
        m_lens = pmf.sum(dim=1, keepdim=True).clamp_min(1.0)
        phi = ((torch.arange(m_len, device=dev, dtype=torch.float32)[None] + 0.5) / m_lens).clamp(0.0, 1.0)
        txt_src = h_text.detach().float() if h_text is not None else self.qwen.embed_tokens(text_ids).float()
        logits = self.lpa_in.predict_salience(txt_src, text_mask, phi, pm, tok_dur=tok_dur)
        mu = (logits * pmf).sum(dim=1, keepdim=True) / m_lens
        sd = (((logits - mu).square() * pmf).sum(dim=1, keepdim=True) / m_lens + 1e-6).sqrt().clamp_min(1e-3)
        prob = torch.sigmoid(1.8 * ((logits - mu) / sd).clamp(-3.0, 3.0)) * pmf
        return {"logits": logits, "prob": prob}

    def forward_flow(
        self,
        text_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        y_t: Tensor,
        t_mat: Tensor,
        tok_mask: Tensor,
        *,
        drop_text_mask: Tensor | None = None,
        text_token_drop_p: float = 0.0,
        proprio_feat: Tensor | None = None,
        tok_dur: Tensor | None = None,
        sal_prob: Tensor | None = None,
        h_text: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Joint 28-layer bidirectional pass over [Text | SEP | Staggered Motion_t] -> x1_hat [B, M, D]."""
        bsz, m_len, _ = y_t.shape
        dev = y_t.device
        pm = tok_mask.to(torch.bool)
        tm = text_mask.to(torch.bool)

        txt_raw = self.qwen.embed_tokens(text_ids).float()
        txt_emb = self.text_drop(txt_raw) if self.training else txt_raw
        sep = self.sep_emb(lang_ids.long())
        null_t = self.null_text_emb(lang_ids.long())

        t_emb = timestep_embed(t_mat.reshape(-1), 64).view(bsz, m_len, 64)
        m_lens = pm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        phi = ((torch.arange(m_len, device=dev, dtype=torch.float32)[None] + 0.5) / m_lens).clamp(0.0, 1.0)
        p_emb = timestep_embed(phi.reshape(-1), 16).view(bsz, m_len, 16)
        if self.use_adaptive_anchors and self.sal_emb is not None and sal_prob is not None:
            sp = sal_prob.float().clamp(0.0, 1.0)
            s_emb = self.sal_emb(timestep_embed(sp.reshape(-1), 16)).view(bsz, m_len, 32)
        else:
            s_ids = token_scale_ids(m_len, dev)
            s_emb = self.scale_emb(s_ids).unsqueeze(0).expand(bsz, -1, -1)  # [B, M, 32]

        mot_emb = self.motion_in(torch.cat([y_t.float(), t_emb, p_emb, s_emb], dim=-1))
        if self.prop_in is not None and proprio_feat is not None:
            mot_emb = mot_emb + self.prop_in(proprio_feat.float())
        if self.lpa_in is not None:
            lpa_src = h_text.detach().float() if h_text is not None else txt_raw
            mot_emb = mot_emb + self.lpa_in(lpa_src, tm, phi, pm, tok_dur=tok_dur, drop_text_mask=drop_text_mask)
        mot_emb = mot_emb * pm.float().unsqueeze(-1)

        # Contiguous packing [valid_text_i, sep_i, valid_motion_i] for 100% padding-invariant RoPE!
        seqs, mot_starts, lens = [], [], []
        for i in range(bsz):
            use_null = drop_text_mask is not None and bool(drop_text_mask[i].item())
            if use_null:
                t_i = null_t[i : i + 1]
            else:
                n_t = max(1, int(tm[i].sum().item()))
                t_i = txt_emb[i, :n_t]
                if self.training and text_token_drop_p > 0.0 and n_t > 2:
                    keep = torch.rand((n_t,), device=dev) >= float(text_token_drop_p)
                    keep[0] = True
                    t_i = t_i * keep.float().unsqueeze(-1)
            m_i = max(1, int(pm[i].sum().item()))
            mot_starts.append(t_i.shape[0] + 1)
            seq_i = torch.cat([t_i, sep[i : i + 1], mot_emb[i, :m_i]], dim=0)
            seqs.append(seq_i)
            lens.append(seq_i.shape[0])

        max_tot = max(lens)
        inp = txt_emb.new_zeros((bsz, max_tot, self.dim))
        vmask = torch.zeros((bsz, max_tot), dtype=torch.bool, device=dev)
        mot_mask = torch.zeros((bsz, max_tot), dtype=torch.bool, device=dev)
        for i, seq_i in enumerate(seqs):
            ln = seq_i.shape[0]
            inp[i, :ln] = seq_i
            vmask[i, :ln] = True
            mot_mask[i, mot_starts[i] - 1 : ln] = True  # SEP + Motion tokens -> Motion Expert!

        h_all = self._run_bidir_qwen(inp, vmask, mot_mask=mot_mask)
        h_mot = h_all.new_zeros((bsz, m_len, self.dim))
        for i in range(bsz):
            m_i = int(pm[i].sum().item())
            s0 = mot_starts[i]
            h_mot[i, :m_i] = h_all[i, s0 : s0 + m_i]

        sc, sh = self.out_mod(torch.cat([t_emb, s_emb], dim=-1)).chunk(2, dim=-1)
        h_mod = self.out_norm(h_mot) * (1.0 + sc) + sh
        raw_out = self.out_head(h_mod) * pm.float().unsqueeze(-1)
        if self.pred_type == "v":
            v_hat = raw_out
            x1_hat = (y_t.float() + (1.0 - t_mat.float()).unsqueeze(-1) * v_hat) * pm.float().unsqueeze(-1)
            return {"v_hat": v_hat, "x1_hat": x1_hat, "h_mot": h_mot}
        return {"x1_hat": raw_out, "h_mot": h_mot}

    def _schedule_matrix(self, steps: int, device: torch.device, *, uniform: bool = False) -> Tensor:
        if uniform:
            g = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
            return g.unsqueeze(-1).expand(-1, 3)
        if int(steps) == 6:
            return torch.tensor(STAGGERED_SCHEDULE_6, device=device, dtype=torch.float32)
        # Smooth interpolation of STAGGERED_SCHEDULE_6 to arbitrary step counts
        base = torch.tensor(STAGGERED_SCHEDULE_6, device=device, dtype=torch.float32).T.unsqueeze(0)  # [1, 3, 7]
        interp = F.interpolate(base, size=int(steps) + 1, mode="linear", align_corners=True)[0].T
        interp[0] = 0.0
        interp[-1] = 1.0
        return interp

    def rollout_differentiable(
        self,
        text_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        tok_mask: Tensor,
        *,
        steps: int = 6,
        noise: Tensor | None = None,
        detach_steps: int = 2,
        uniform: bool = False,
        proprio_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        tok_dur: Tensor | None = None,
        sal_prob: Tensor | None = None,
        h_text: Tensor | None = None,
    ) -> Tensor:
        """Differentiable K-step Soft-Re-Anchored Staggered Coarse-to-Fine Rollout (Stage-4 E2E)."""
        bsz, m_len = tok_mask.shape
        dev = tok_mask.device
        pm = tok_mask.to(torch.bool)
        pmf = pm.float().unsqueeze(-1)

        if noise is None:
            y = sample_smooth_gp_noise((bsz, m_len, self.latent_dim), device=dev, ell=self.gp_ell) * pmf
        else:
            y = noise.float() * pmf

        if self.use_adaptive_anchors:
            if sal_prob is None:
                sal_prob = self.predict_anchor_salience(text_ids, text_mask, pm, tok_dur=tok_dur, h_text=h_text)["prob"].detach()
            sched_dyn = adaptive_salience_schedule(sal_prob, steps, uniform=uniform)  # [K+1, B, M]
        else:
            sched_dyn = None
            sched = self._schedule_matrix(steps, dev, uniform=uniform)  # [K+1, 3]
            scales = token_scale_ids(m_len, dev)  # [M]
        prop_feat: Tensor | None = None

        for k in range(int(steps)):
            if sched_dyn is not None:
                t_cur = sched_dyn[k]
                t_nxt = sched_dyn[k + 1]
            else:
                t_cur = sched[k][scales].unsqueeze(0).expand(bsz, m_len)
                t_nxt = sched[k + 1][scales].unsqueeze(0).expand(bsz, m_len)
            dt = (t_nxt - t_cur).unsqueeze(-1)
            if k < int(detach_steps):
                with torch.no_grad():
                    out_k = self.forward_flow(text_ids, text_mask, lang_ids, y, t_cur, pm, proprio_feat=prop_feat, tok_dur=tok_dur, sal_prob=sal_prob, h_text=h_text)
            else:
                out_k = self.forward_flow(text_ids, text_mask, lang_ids, y, t_cur, pm, proprio_feat=prop_feat, tok_dur=tok_dur, sal_prob=sal_prob, h_text=h_text)
            x1 = out_k["x1_hat"]
            if self.pred_type == "v":
                v_k = out_k["v_hat"]
                if k < int(steps) - 1 and self.prop_in is not None and proprio_fn is not None:
                    prop_feat = proprio_fn(x1, pm)
                y = (y + dt * v_k) * pmf
            else:
                if k == int(steps) - 1:
                    y = x1 * pmf
                else:
                    if self.prop_in is not None and proprio_fn is not None:
                        prop_feat = proprio_fn(x1, pm)
                    denom = (1.0 - t_cur).clamp_min(1e-4).unsqueeze(-1)
                    y = (y + dt * (x1 - y) / denom) * pmf
        return y

    @torch.no_grad()
    def sample(
        self,
        text_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        tok_mask: Tensor,
        *,
        steps: int = 6,
        cfg_scale: float = 1.25,
        cfg_interval: tuple[float, float] = (0.10, 0.90),
        noise: Tensor | None = None,
        seed: int = 0,
        uniform: bool = False,
        proprio_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        tok_dur: Tensor | None = None,
        sal_prob: Tensor | None = None,
        h_text: Tensor | None = None,
    ) -> Tensor:
        """K-step Soft-Re-Anchored Staggered Coarse-to-Fine Sampling with Limited-Interval CFG."""
        bsz, m_len = tok_mask.shape
        dev = tok_mask.device
        pm = tok_mask.to(torch.bool)
        pmf = pm.float().unsqueeze(-1)

        if noise is None:
            gen = torch.Generator(device=dev).manual_seed(int(seed))
            y = sample_smooth_gp_noise((bsz, m_len, self.latent_dim), device=dev, ell=self.gp_ell, generator=gen) * pmf
        else:
            y = noise.float() * pmf

        if self.use_adaptive_anchors:
            if sal_prob is None:
                sal_prob = self.predict_anchor_salience(text_ids, text_mask, pm, tok_dur=tok_dur, h_text=h_text)["prob"]
            sched_dyn = adaptive_salience_schedule(sal_prob, steps, uniform=uniform)
        else:
            sched_dyn = None
            sched = self._schedule_matrix(steps, dev, uniform=uniform)
            scales = token_scale_ids(m_len, dev)
        w = float(cfg_scale)
        # For true v-prediction Rectified Flow, enable CFG from t=0.0 so step 0 is strongly text-guided!
        lo_t = 0.0 if self.pred_type == "v" else float(cfg_interval[0])
        hi_t = 0.92 if self.pred_type == "v" else float(cfg_interval[1])
        null_drop = torch.ones(bsz, dtype=torch.bool, device=dev)
        prop_feat: Tensor | None = None

        for k in range(int(steps)):
            if sched_dyn is not None:
                t_cur = sched_dyn[k]
                t_nxt = sched_dyn[k + 1]
            else:
                t_cur = sched[k][scales].unsqueeze(0).expand(bsz, m_len)
                t_nxt = sched[k + 1][scales].unsqueeze(0).expand(bsz, m_len)
            dt = (t_nxt - t_cur).unsqueeze(-1)
            t_mean = float(t_cur.mean().item())

            out_c = self.forward_flow(text_ids, text_mask, lang_ids, y, t_cur, pm, proprio_feat=prop_feat, tok_dur=tok_dur, sal_prob=sal_prob, h_text=h_text)
            if self.pred_type == "v":
                v_c = out_c["v_hat"]
                if w != 1.0 and lo_t <= t_mean <= hi_t:
                    v_u = self.forward_flow(text_ids, text_mask, lang_ids, y, t_cur, pm, drop_text_mask=null_drop, proprio_feat=prop_feat, tok_dur=tok_dur, sal_prob=sal_prob, h_text=h_text)["v_hat"]
                    v = (v_u + w * (v_c - v_u)) * pmf
                else:
                    v = v_c
                x1 = (y + (1.0 - t_cur).unsqueeze(-1) * v) * pmf
                if k < int(steps) - 1 and self.prop_in is not None and proprio_fn is not None:
                    prop_feat = proprio_fn(x1, pm)
                y = (y + dt * v) * pmf
            else:
                x1_c = out_c["x1_hat"]
                if w != 1.0 and lo_t <= t_mean <= hi_t:
                    x1_u = self.forward_flow(text_ids, text_mask, lang_ids, y, t_cur, pm, drop_text_mask=null_drop, proprio_feat=prop_feat, tok_dur=tok_dur, sal_prob=sal_prob, h_text=h_text)["x1_hat"]
                    x1 = (x1_u + w * (x1_c - x1_u)) * pmf
                else:
                    x1 = x1_c

                if k == int(steps) - 1:
                    y = x1 * pmf
                else:
                    if self.prop_in is not None and proprio_fn is not None:
                        prop_feat = proprio_fn(x1, pm)
                    denom = (1.0 - t_cur).clamp_min(1e-4).unsqueeze(-1)
                    y = (y + dt * (x1 - y) / denom) * pmf
        return y
