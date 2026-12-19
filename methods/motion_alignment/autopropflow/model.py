"""Method 9: AutoPropFlow — VQ-Free Continuous Autoregressive Qwen3-0.6B + 3D Proprioceptive Chunk Flow.

Unites the two complementary paradigms of 3D Sign Language Production into one clean single-backbone
architecture (same Qwen3-0.6B-Base-en-zh-de backbone family as SEEL, ZERO Vector Quantization!):
  1. Native Causal Autoregressive LLM (Qwen3-0.6B + LoRA r=32):
     Reads the spoken sentence as a native causal prefix followed by continuous 4-token motion chunks
     (C=4 latent tokens = 8 frames = 0.32s), each enriched with its exact 3D SMPL-X proprioceptive
     kinematic state (mean + end-boundary 3D body/wrist/palm/handshape/velocity). Tracks exact
     word-by-word sequential sign progression and natural completion (<EOS>) without NAR phase blur.
  2. Lossless Continuous Codec + Continuous GET (0.24/0.27 DTW-JPE floor, 15x lower than VQ):
     Eliminates discrete VQ codebook quantization, STE bias, and handshape blurring completely.
  3. 4-Step Clean-Sample (x1) Chunk Flow Head (MAR / ARFM style):
     Generates each continuous 4-token chunk y_m in R^{4 x 96} conditioned on Qwen3 hidden state h_m
     and exact previous-chunk 3D boundary state, trained with Diffusion-Forcing history noise
     augmentation (zero exposure bias!), boundary velocity stitching, parallel 3D SMPL-X FK +
     SO(3) canonical handshape supervision, and unconditional prompt dropout for AR-CFG.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Qwen3Config, Qwen3Model

from ..kineflow_llm.kinematic_flow import PROPRIO_3D_DIM, _timestep_embed
from ..kineflow_llm.qwen_backbone import DEFAULT_QWEN_PATH, inject_qwen_lora

CHUNK_SIZE = 4  # 4 stride-2 latent tokens = 8 frames = 0.32s per AR step
CHUNK_LATENT_DIM = CHUNK_SIZE * 96  # 384-D continuous latent per chunk
CHUNK_PROPRIO_DIM = PROPRIO_3D_DIM * 2  # 300-D (150-D chunk mean + 150-D chunk end boundary)


def chunk_sequence(
    y: Tensor,
    proprio: Tensor,
    mask: Tensor,
    *,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, Tensor]:
    """Slice token-rate [B, S, 96] latents & [B, S, 150] 3D proprio into [B, M, C, ...] chunks.

    Returns:
      - y_chunks:      [B, M, C, 96]
      - p_summary:     [B, M, 300] (chunk mean 150-D + chunk last-valid 150-D)
      - prev_boundary: [B, M, 150] (previous chunk's last-valid 3D proprio state; 0 for m=0)
      - chunk_mask:    [B, M] bool (valid chunk)
      - token_mask:    [B, M, C] bool (valid tokens inside each chunk)
      - eos_target:    [B, M] float (1.0 on the final valid chunk of each clip, 0.0 elsewhere)
      - progress:      [B, M] float in (0, 1] normalized chunk progress (m+1)/M_i
    """
    bsz, sl, dim = y.shape
    c = int(chunk_size)
    m_len = (sl + c - 1) // c
    pad_s = m_len * c - sl
    if pad_s > 0:
        y_pad = F.pad(y, (0, 0, 0, pad_s))
        p_pad = F.pad(proprio, (0, 0, 0, pad_s))
        m_pad = F.pad(mask.to(torch.bool), (0, pad_s), value=False)
    else:
        y_pad, p_pad, m_pad = y, proprio, mask.to(torch.bool)

    yc = y_pad.view(bsz, m_len, c, dim)
    pc = p_pad.view(bsz, m_len, c, PROPRIO_3D_DIM)
    mc = m_pad.view(bsz, m_len, c)
    cmask = mc.any(dim=-1)  # [B, M]

    # Mean over valid tokens in chunk + last valid token in chunk
    mcf = mc.float().unsqueeze(-1)  # [B, M, C, 1]
    p_mean = (pc * mcf).sum(dim=2) / mcf.sum(dim=2).clamp_min(1.0)  # [B, M, 150]
    last_idx = (mc.long().sum(dim=-1) - 1).clamp_min(0)  # [B, M]
    idx_exp = last_idx[:, :, None, None].expand(bsz, m_len, 1, PROPRIO_3D_DIM)
    p_end = pc.gather(2, idx_exp).squeeze(2) * cmask.float().unsqueeze(-1)  # [B, M, 150]
    p_summary = torch.cat([p_mean, p_end], dim=-1) * cmask.float().unsqueeze(-1)

    prev_b = torch.zeros_like(p_end)
    if m_len > 1:
        prev_b[:, 1:] = p_end[:, :-1]

    # Exact EOS target: 1.0 at the last valid chunk of each clip
    n_chunks = cmask.long().sum(dim=1).clamp_min(1)  # [B]
    arange_m = torch.arange(m_len, device=y.device)[None, :]
    eos_target = (arange_m == (n_chunks[:, None] - 1)).float() * cmask.float()
    progress = ((arange_m.float() + 1.0) / n_chunks[:, None].float()).clamp(0.0, 1.0) * cmask.float()

    return {
        "y_chunks": yc,
        "p_summary": p_summary,
        "prev_boundary": prev_b,
        "chunk_mask": cmask,
        "token_mask": mc,
        "eos_target": eos_target,
        "progress": progress,
    }


class _AdaLNResBlock(nn.Module):
    """Lightweight MAR-style AdaLN-Zero MLP residual block for fast per-chunk flow denoising."""

    def __init__(self, width: int, cond_dim: int, dropout: float = 0.08):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, width * 3))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        shift, scale, gate = self.mod(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.ffn(h)


class ChunkProprioFlowHead(nn.Module):
    """MAR/ARFM-style 4-step Clean-Sample (x1) Flow Head operating on continuous [C=4, 96] chunks."""

    def __init__(
        self,
        llm_dim: int = 1024,
        *,
        chunk_size: int = CHUNK_SIZE,
        latent_dim: int = 96,
        proprio_dim: int = PROPRIO_3D_DIM,
        width: int = 768,
        depth: int = 4,
        dropout: float = 0.08,
        sigma_body: float = 0.65,
        sigma_hand: float = 0.85,
    ):
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.latent_dim = int(latent_dim)
        self.flat_dim = self.chunk_size * self.latent_dim
        self.sigma_body = float(sigma_body)
        self.sigma_hand = float(sigma_hand)

        # Fuse Qwen3 conditioning h_m + previous chunk's exact 3D boundary state + timestep t
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(llm_dim + proprio_dim),
            nn.Linear(llm_dim + proprio_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.time_proj = nn.Sequential(
            nn.Linear(128, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        # Lightweight deterministic mean anchor mu_chunk(h_m, prev_3d) for smooth residual flow
        self.anchor_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, self.flat_dim),
        )
        self.in_proj = nn.Linear(self.flat_dim * 2, width)
        self.blocks = nn.ModuleList([_AdaLNResBlock(width, width, dropout=dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, self.flat_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _sigma_vec(self, ref: Tensor, sb: float | None = None, sh: float | None = None) -> Tensor:
        s_b = self.sigma_body if sb is None else float(sb)
        s_h = self.sigma_hand if sh is None else float(sh)
        per_tok = ref.new_tensor([s_b] * 24 + [s_h] * 48 + [s_b] * 24)
        return per_tok.repeat(self.chunk_size)  # [C*96]

    def forward(
        self,
        y_t: Tensor,
        t: Tensor,
        h_llm: Tensor,
        prev_3d: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Predict clean chunk y_hat_1 [N, C, 96] and anchor mu_chunk [N, C, 96] for N flattened chunks."""
        n = y_t.shape[0]
        cond_base = self.cond_proj(torch.cat([h_llm.float(), prev_3d.float()], dim=-1))
        mu_flat = self.anchor_head(cond_base)
        cond = cond_base + self.time_proj(_timestep_embed(t.float(), 128))
        y_flat = y_t.float().reshape(n, self.flat_dim)
        h = self.in_proj(torch.cat([y_flat - mu_flat, mu_flat], dim=-1))
        for blk in self.blocks:
            h = blk(h, cond)
        y1_flat = mu_flat + self.out_proj(self.out_norm(h))
        return y1_flat.view(n, self.chunk_size, self.latent_dim), mu_flat.view(n, self.chunk_size, self.latent_dim)

    def sample_chunk(
        self,
        h_cond: Tensor,
        prev_3d: Tensor,
        *,
        h_uncond: Tensor | None = None,
        cfg_scale: float = 1.0,
        steps: int = 4,
        noise: Tensor | None = None,
        sigma_body: float | None = None,
        sigma_hand: float | None = None,
    ) -> Tensor:
        """Sample a single continuous chunk [B, C, 96] in K=4 Euler steps with optional Mid-Step CFG."""
        bsz = h_cond.shape[0]
        dev = h_cond.device
        sig = self._sigma_vec(h_cond, sigma_body, sigma_hand).view(1, self.chunk_size, self.latent_dim)
        if noise is None:
            noise = torch.randn(bsz, self.chunk_size, self.latent_dim, device=dev)
        # Anchor-centered anisotropic prior around conditional chunk anchor
        with torch.no_grad():
            cond_base = self.cond_proj(torch.cat([h_cond.float(), prev_3d.float()], dim=-1))
            mu_c = self.anchor_head(cond_base).view(bsz, self.chunk_size, self.latent_dim)
        y = mu_c + noise.float() * sig

        grid = torch.linspace(0.0, 1.0, int(steps) + 1, device=dev, dtype=torch.float32)
        w = float(cfg_scale)
        use_cfg = (w != 1.0) and (h_uncond is not None)
        for k in range(int(steps)):
            t_cur = grid[k].expand(bsz)
            dt = grid[k + 1] - grid[k]
            y1_c, _ = self.forward(y, t_cur, h_cond, prev_3d)
            if use_cfg and k < int(steps) - 1:
                assert h_uncond is not None
                y1_u, _ = self.forward(y, t_cur, h_uncond, prev_3d)
                y1 = y1_u + w * (y1_c - y1_u)
            else:
                y1 = y1_c
            if k == int(steps) - 1:
                y = y1
            else:
                denom = (1.0 - grid[k]).clamp_min(1e-4)
                y = y + dt * (y1 - y) / denom
        return y


class AutoPropFlowModel(nn.Module):
    """VQ-Free Continuous Autoregressive Qwen3-0.6B + 3D Proprioceptive Chunk Flow Model."""

    def __init__(
        self,
        qwen_path: str | Path | None = DEFAULT_QWEN_PATH,
        *,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.05,
        chunk_size: int = CHUNK_SIZE,
        flow_width: int = 768,
        flow_depth: int = 4,
        sigma_body: float = 0.65,
        sigma_hand: float = 0.85,
        num_langs: int = 3,
        qwen_config_override: dict | None = None,
    ):
        super().__init__()
        self.chunk_size = int(chunk_size)
        if qwen_config_override is not None:
            qcfg = Qwen3Config(**qwen_config_override)
            self.qwen = Qwen3Model(qcfg)
        else:
            assert qwen_path is not None
            self.qwen = Qwen3Model.from_pretrained(
                str(qwen_path),
                local_files_only=True,
                dtype=torch.bfloat16,
                trust_remote_code=False,
            )
        self.qwen.requires_grad_(False)
        inject_qwen_lora(
            self.qwen,
            r=int(lora_r),
            alpha=float(lora_alpha),
            dropout=float(lora_dropout),
        )
        llm_dim = int(self.qwen.config.hidden_size)
        self.llm_dim = llm_dim

        # Learned language-conditioned <BOS_SIGN> & <NULL_PROMPT> tokens in Qwen3 embedding space
        self.bos_sign = nn.Embedding(num_langs, llm_dim)
        self.null_prompt = nn.Embedding(num_langs, llm_dim)
        nn.init.normal_(self.bos_sign.weight, std=0.02)
        nn.init.normal_(self.null_prompt.weight, std=0.02)

        # Continuous motion-chunk + 3D proprioceptive summary -> Qwen3 token embedding
        self.chunk_in = nn.Sequential(
            nn.LayerNorm(self.chunk_size * 96 + CHUNK_PROPRIO_DIM),
            nn.Linear(self.chunk_size * 96 + CHUNK_PROPRIO_DIM, llm_dim),
            nn.SiLU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.out_norm = nn.LayerNorm(llm_dim)
        self.eos_head = nn.Sequential(
            nn.Linear(llm_dim, llm_dim // 4),
            nn.SiLU(),
            nn.Linear(llm_dim // 4, 1),
        )
        self.prog_head = nn.Sequential(
            nn.Linear(llm_dim, llm_dim // 4),
            nn.SiLU(),
            nn.Linear(llm_dim // 4, 1),
        )
        self.flow_head = ChunkProprioFlowHead(
            llm_dim=llm_dim,
            chunk_size=self.chunk_size,
            latent_dim=96,
            proprio_dim=PROPRIO_3D_DIM,
            width=int(flow_width),
            depth=int(flow_depth),
            sigma_body=float(sigma_body),
            sigma_hand=float(sigma_hand),
        )

    def trainable_state_dict(self) -> dict[str, Tensor]:
        """Return compact checkpoint containing ONLY LoRA weights + continuous AR/flow heads (zero frozen base)."""
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not (k.startswith("qwen.") and ".lora_" not in k)
        }

    def load_trainable_state_dict(self, state: dict[str, Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("qwen.") and ".lora_" not in k)]
        if unexpected or bad_missing:
            raise ValueError(f"AutoPropFlow state mismatch: unexpected={unexpected[:5]}, missing={bad_missing[:5]}")

    def embed_chunk(self, y_chunk: Tensor, p_summary: Tensor) -> Tensor:
        """Project continuous chunk [B, ..., C, 96] + 3D summary [B, ..., 300] into Qwen3 space [B, ..., D]."""
        lead = y_chunk.shape[:-2]
        flat = torch.cat([y_chunk.float().reshape(*lead, -1), p_summary.float()], dim=-1)
        return self.chunk_in(flat)

    def forward_teacher_forced(
        self,
        text_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        y_chunks: Tensor,
        p_summary: Tensor,
        chunk_mask: Tensor,
        *,
        drop_text_mask: Tensor | None = None,
        hist_noise_std: float = 0.0,
    ) -> dict[str, Tensor]:
        """Single parallel causal pass through Qwen3-0.6B producing hidden states h_1..h_M for all M chunks.

        Input sequence layout per clip (right-padded text + bos + M-1 history chunks):
          We pack valid text tokens + <BOS_SIGN> + chunks 0..M-2 contiguously per item so RoPE
          position IDs are 100% invariant to text padding!
        """
        bsz, m_len = chunk_mask.shape
        dev = text_ids.device
        q_dtype = self.qwen.embed_tokens.weight.dtype

        txt_emb = self.qwen.embed_tokens(text_ids).float()  # [B, L, D]
        bos = self.bos_sign(lang_ids.long())  # [B, D]
        null_p = self.null_prompt(lang_ids.long())  # [B, D]

        # Diffusion-Forcing history noise augmentation on chunks 0..M-2 (eliminates exposure bias!)
        if self.training and float(hist_noise_std) > 0.0 and m_len > 1:
            n_scale = torch.rand((bsz, 1, 1, 1), device=dev) * float(hist_noise_std)
            y_hist = y_chunks[:, :-1].float() + torch.randn_like(y_chunks[:, :-1].float()) * n_scale
        else:
            y_hist = y_chunks[:, :-1].float()

        chunk_emb = self.embed_chunk(y_hist, p_summary[:, :-1]) if m_len > 1 else txt_emb.new_zeros((bsz, 0, self.llm_dim))

        # Pack [valid_text_i, bos_i, chunk_emb_i[:m_i-1]] contiguously so RoPE has ZERO padding gaps!
        seq_list = []
        motion_start = []
        tot_lens = []
        for i in range(bsz):
            use_null = drop_text_mask is not None and bool(drop_text_mask[i].item())
            if use_null:
                t_i = null_p[i : i + 1]
            else:
                ln_t = int(text_mask[i].sum().item())
                t_i = txt_emb[i, : max(1, ln_t)]
            m_i = int(chunk_mask[i].sum().item())
            motion_start.append(t_i.shape[0])
            c_i = chunk_emb[i, : max(0, m_i - 1)]
            seq_i = torch.cat([t_i, bos[i : i + 1], c_i], dim=0)
            seq_list.append(seq_i)
            tot_lens.append(seq_i.shape[0])

        max_tot = max(tot_lens)
        inp = txt_emb.new_zeros((bsz, max_tot, self.llm_dim))
        attn_m = torch.zeros((bsz, max_tot), dtype=torch.long, device=dev)
        for i, seq_i in enumerate(seq_list):
            ln = seq_i.shape[0]
            inp[i, :ln] = seq_i
            attn_m[i, :ln] = 1

        out = self.qwen(
            inputs_embeds=inp.to(q_dtype),
            attention_mask=attn_m,
            use_cache=False,
        ).last_hidden_state.float()

        # Gather hidden states h_1..h_M aligned with target chunks 0..M-1
        h_chunks = out.new_zeros((bsz, m_len, self.llm_dim))
        for i in range(bsz):
            m_i = int(chunk_mask[i].sum().item())
            s0 = motion_start[i]
            h_chunks[i, :m_i] = out[i, s0 : s0 + m_i]

        h_norm = self.out_norm(h_chunks) * chunk_mask.float().unsqueeze(-1)
        eos_logits = self.eos_head(h_norm).squeeze(-1)
        prog_pred = torch.sigmoid(self.prog_head(h_norm).squeeze(-1)) * chunk_mask.float()
        return {
            "h_chunks": h_norm,
            "eos_logits": eos_logits,
            "prog_pred": prog_pred,
        }

    @torch.no_grad()
    def generate_chunks(
        self,
        text_ids: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        *,
        codec: nn.Module,
        scale: nn.Module,
        fk: nn.Module,
        max_chunks: int = 45,
        min_chunks: int = 5,
        eos_threshold: float = 0.50,
        steps_flow: int = 4,
        cfg_scale: float = 1.25,
        sigma_body: float | None = None,
        sigma_hand: float | None = None,
        override_chunks: int | None = None,
        seed: int = 0,
    ) -> tuple[Tensor, int]:
        """Autoregressive KV-cached continuous chunk generation for batch=1 clip (fast & exact!)."""
        assert text_ids.shape[0] == 1, "KV-cached exact AR generation operates per clip (or call batched helper)"
        dev = text_ids.device
        q_dtype = self.qwen.embed_tokens.weight.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        use_cfg = float(cfg_scale) != 1.0

        # Prefill conditional prompt: [valid_text, <BOS_SIGN>]
        ln_t = max(1, int(text_mask[0].sum().item()))
        t_emb = self.qwen.embed_tokens(text_ids[:, :ln_t]).float()
        bos = self.bos_sign(lang_ids.long())[:, None, :]
        prefill_c = torch.cat([t_emb, bos], dim=1).to(q_dtype)
        out_c = self.qwen(inputs_embeds=prefill_c, use_cache=True)
        past_c = out_c.past_key_values
        h_c = self.out_norm(out_c.last_hidden_state[:, -1, :].float())

        past_u = None
        h_u = None
        if use_cfg:
            null_p = self.null_prompt(lang_ids.long())[:, None, :]
            prefill_u = torch.cat([null_p, bos], dim=1).to(q_dtype)
            out_u = self.qwen(inputs_embeds=prefill_u, use_cache=True)
            past_u = out_u.past_key_values
            h_u = self.out_norm(out_u.last_hidden_state[:, -1, :].float())

        from ..kineflow_llm.kinematic_flow import extract_proprioceptive_3d

        prev_3d = torch.zeros(1, PROPRIO_3D_DIM, device=dev)
        chunks_y: list[Tensor] = []
        limit = int(override_chunks) if override_chunks is not None else int(max_chunks)

        for m_idx in range(limit):
            noise = torch.randn(1, self.chunk_size, 96, device=dev, generator=gen)
            y_m = self.flow_head.sample_chunk(
                h_c,
                prev_3d,
                h_uncond=h_u,
                cfg_scale=float(cfg_scale),
                steps=int(steps_flow),
                noise=noise,
                sigma_body=sigma_body,
                sigma_hand=sigma_hand,
            )  # [1, C, 96]
            chunks_y.append(y_m)

            # Check natural <EOS> completion
            p_eos = float(torch.sigmoid(self.eos_head(h_c)).item())
            if override_chunks is None and (m_idx + 1) >= int(min_chunks) and p_eos >= float(eos_threshold):
                break
            if m_idx + 1 >= limit:
                break

            # Decode realized chunk through frozen lossless codec + sparse SMPL-X FK for exact 3D proprioception!
            # Use last 2 chunks for smooth decoder temporal receptive field, then slice current chunk!
            ctx_y = torch.cat(chunks_y[-2:], dim=1)  # [1, C or 2C, 96]
            cm = torch.ones(1, ctx_y.shape[1], dtype=torch.bool, device=dev)
            pose_ctx = codec.decode(scale.inverse(ctx_y, cm), cm).float()
            pose_s = pose_ctx[:, 0::2][:, -self.chunk_size :]  # [1, C, 133]
            j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=256)
            p150 = extract_proprioceptive_3d(
                j76.view(1, self.chunk_size, 76, 3),
                lh21.view(1, self.chunk_size, 21, 3),
                rh21.view(1, self.chunk_size, 21, 3),
                torch.ones(1, self.chunk_size, dtype=torch.bool, device=dev),
            )  # [1, C, 150]
            p_mean = p150.mean(dim=1)
            p_end = p150[:, -1, :]
            p_sum = torch.cat([p_mean, p_end], dim=-1)
            prev_3d = p_end

            nxt_emb = self.embed_chunk(y_m, p_sum)[:, None, :].to(q_dtype)
            out_c = self.qwen(inputs_embeds=nxt_emb, past_key_values=past_c, use_cache=True)
            past_c = out_c.past_key_values
            h_c = self.out_norm(out_c.last_hidden_state[:, -1, :].float())
            if use_cfg:
                out_u = self.qwen(inputs_embeds=nxt_emb, past_key_values=past_u, use_cache=True)
                past_u = out_u.past_key_values
                h_u = self.out_norm(out_u.last_hidden_state[:, -1, :].float())

        y_full = torch.cat(chunks_y, dim=1)  # [1, M*C, 96]
        return y_full, len(chunks_y)
