"""Clean-Sample Articulated Residual Flow Head with 3D Proprioceptive Feedback & Articulated Self-Flow.

Synthesizes three core ideas into a lightweight (~7.5M params) 4-step continuous kinematic head
operating on top of 1-pass Qwen3-0.6B world states Z_LLM and anchor mu_anchor:
  1. Clean-Sample (x1) Anchor-Centered Flow (DirectMotion + MSFM contraction):
     Generates y starting from an anchor-centered Gaussian prior y_0 = mu_anchor + sigma_0 * eps,
     predicting clean on-manifold latents y_hat_1 = mu_anchor + delta_1 directly (never off-manifold
     velocities!), inducing v_phi = (y_hat_1 - y_t) / (1 - t).
  2. Closed-Loop 3D Proprioceptive Geometric Feedback (MoGeFi generalized to text-only SLP):
     At refinement steps k >= 1, decodes the current clean proposal through frozen A4 codec + sparse
     SMPL-X FK to extract 150-D exact 3D body/wrist/palm/handshape/velocity state and injects it via
     a zero-initialized residual feedback encoder so the flow directly observes arm->wrist->hand
     kinematic chain errors in 3D space.
  3. Articulated Self-Flow (Semantic Self-Flow adapted to Sign Language):
     With probability p_asym during training, assigns heterogeneous noise levels (tau_body, tau_hand)
     and aligns intermediate student features to an EMA teacher seeing the uniform cleaner view
     min(tau_body, tau_hand), breaking local inertia shortcuts and enforcing text-hand-body grounding.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..articulated_bridge_field.soft_dtw import extract_articulated_3d_state, hand_canonical_frame
from ..core.codec.layers import TemporalTransformerBlock

_HAND_KEY_IDX = (4, 8, 12, 16, 20, 5)  # 5 fingertips + index MCP
PROPRIO_3D_DIM = 150  # 36(body) + 15(wrist) + 6(palm) + 36(hand_world) + 36(hand_canon) + 21(vel)


def _timestep_embed(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding for scalar timesteps t in [0, 1] of shape [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half))
    ang = t.float().unsqueeze(-1) * freqs[None] * 100.0
    out = torch.cat([ang.sin(), ang.cos()], dim=-1)
    if out.shape[-1] < dim:
        out = F.pad(out, (0, dim - out.shape[-1]))
    return out


def extract_proprioceptive_3d(
    joints76: Tensor,
    lhand21: Tensor,
    rhand21: Tensor,
    mask: Tensor,
) -> Tensor:
    """Extract normalized 150-D 3D proprioceptive kinematic state [B, S, 150] from sparse SMPL-X FK.

    Channels (all dimensionless O(1)):
      - 36D: 12 pelvis-relative upper-body joints / 0.25 m
      - 15D: 5 wrist-to-body relations (lw-neck, rw-neck, lw-rw, lw-nose, rw-nose) / 0.25 m
      -  6D: left & right unit palm normals
      - 36D: 2x6 wrist-frame fingertip/MCP coords / 0.08 m (captures wrist orientation!)
      - 36D: 2x6 SO(3)-invariant canonical palm-frame fingertip/MCP coords / 0.05 m (pure handshape!)
      - 21D: finite-difference 3D velocities of wrists (15D) + palm normals (6D)
    """
    st = extract_articulated_3d_state(joints76, lhand21, rhand21)
    idx = list(_HAND_KEY_IDX)

    body = st["body"].flatten(-2) / 0.25  # [B, S, 36]
    wrist = st["wrist"].flatten(-2) / 0.25  # [B, S, 15]
    palm = st["palm"].flatten(-2)  # [B, S, 6]

    lh_w = st["lhand"][..., idx, :].flatten(-2) / 0.08  # [B, S, 18]
    rh_w = st["rhand"][..., idx, :].flatten(-2) / 0.08  # [B, S, 18]

    lh_c = hand_canonical_frame(st["lhand"])[..., idx, :].flatten(-2) / 0.05  # [B, S, 18]
    rh_c = hand_canonical_frame(st["rhand"])[..., idx, :].flatten(-2) / 0.05  # [B, S, 18]

    # Temporal velocities (zero at t=0)
    wp = torch.cat([wrist, palm], dim=-1)  # [B, S, 21]
    vel = torch.zeros_like(wp)
    if wp.shape[1] > 1:
        vel[:, 1:] = (wp[:, 1:] - wp[:, :-1]) * 3.0

    feat = torch.cat([body, wrist, palm, lh_w, rh_w, lh_c, rh_c, vel], dim=-1)
    return feat.clamp(-10.0, 10.0) * mask.float().unsqueeze(-1)


class _AdaLNMod(nn.Module):
    """Lightweight AdaLN-Zero residual modulation for timestep + part-noise conditioning."""

    def __init__(self, width: int, cond_dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, width * 2))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


class ArticulatedKinematicFlowHead(nn.Module):
    """Lightweight (~7.5M) Clean-Sample (x1) Residual Flow Head with 3D Proprioceptive Feedback.

    Conditioned on 1-pass Qwen3 semantic world states Z_LLM [B, S, llm_dim] and anchor mu_anchor
    [B, S, 96], refines noisy latent states y_t into clean on-manifold latents y_hat_1 in K=4 steps.
    """

    def __init__(
        self,
        llm_dim: int = 384,
        latent_dim: int = 96,
        *,
        width: int = 384,
        heads: int = 6,
        layers: int = 4,
        dropout: float = 0.10,
        sigma_body: float = 0.40,
        sigma_hand: float = 0.70,
        proprio_dim: int = PROPRIO_3D_DIM,
    ):
        super().__init__()
        self.llm_dim = int(llm_dim)
        self.latent_dim = int(latent_dim)
        self.width = int(width)
        self.layers = int(layers)
        self.sigma_body = float(sigma_body)
        self.sigma_hand = float(sigma_hand)

        # Input fusion: noisy residual (y_t - mu_anchor), mu_anchor, and Z_LLM
        self.llm_proj = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, width))
        self.state_proj = nn.Linear(latent_dim * 2, width)

        # Per-part noise timestep conditioner: (tau_body, tau_hand) -> width
        self.time_mlp = nn.Sequential(
            nn.Linear(128, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

        # 3D Proprioceptive Geometric Feedback Encoder (zero-init output so k=0 / no-feedback is identity!)
        self.feedback_enc = nn.Sequential(
            nn.LayerNorm(proprio_dim),
            nn.Linear(proprio_dim, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, width),
        )
        self.feedback_conv = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=4)
        self.feedback_gate = nn.Linear(width, width)
        nn.init.zeros_(self.feedback_gate.weight)
        nn.init.zeros_(self.feedback_gate.bias)

        self.blocks = nn.ModuleList(
            [TemporalTransformerBlock(width, heads=heads, dropout=dropout) for _ in range(layers)]
        )
        self.mods = nn.ModuleList([_AdaLNMod(width, width) for _ in range(layers)])

        # Self-Flow representation alignment projector (on middle block output)
        self.rep_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))

        # Part-factored clean residual output heads (zero-init so initial prediction == mu_anchor!)
        self.out_norm = nn.LayerNorm(width)
        self.out_parts = nn.ModuleList([nn.Linear(width, 24) for _ in range(4)])
        for head in self.out_parts:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        y_t: Tensor,
        tau_body: Tensor,
        tau_hand: Tensor,
        z_llm: Tensor,
        mu_anchor: Tensor,
        mask: Tensor,
        *,
        proprio_3d: Tensor | None = None,
        return_rep: bool = False,
    ) -> tuple[Tensor, Tensor] | Tensor:
        """Predict clean on-manifold latent y_hat_1 [B, S, 96] (and optional mid-layer feature).

        Args:
            y_t:        [B, S, 96] current latent state at noise time (t=0 prior, t=1 clean)
            tau_body:   [B] float in [0, 1] progress level for body+face channels (0=noisy, 1=clean)
            tau_hand:   [B] float in [0, 1] progress level for lhand+rhand channels (0=noisy, 1=clean)
            z_llm:      [B, S, llm_dim] 1-pass Qwen3 semantic world states
            mu_anchor:  [B, S, 96] kinematic anchor from Qwen3
            mask:       [B, S] bool valid motion token mask
            proprio_3d: Optional [B, S, 150] decoded 3D proprioceptive geometric feedback
        """
        m = mask.to(torch.bool)
        mf = m.float().unsqueeze(-1)

        t_emb = torch.cat([_timestep_embed(tau_body, 64), _timestep_embed(tau_hand, 64)], dim=-1)
        cond = self.time_mlp(t_emb)  # [B, width]

        h = self.llm_proj(z_llm.float()) + self.state_proj(
            torch.cat([(y_t.float() - mu_anchor.float()), mu_anchor.float()], dim=-1)
        )

        if proprio_3d is not None:
            g = self.feedback_enc(proprio_3d.float()) * mf
            g = g + self.feedback_conv(g.transpose(1, 2)).transpose(1, 2) * mf
            h = h + self.feedback_gate(F.silu(g)) * mf

        mid_idx = self.layers // 2 - 1
        mid_rep = None
        for idx, (blk, mod) in enumerate(zip(self.blocks, self.mods, strict=True)):
            h = blk(mod(h, cond), m)
            if idx == mid_idx:
                mid_rep = h

        hn = self.out_norm(h)
        delta_1 = torch.cat([head(hn) for head in self.out_parts], dim=-1)
        y_hat_1 = (mu_anchor.float() + delta_1) * mf

        if return_rep:
            assert mid_rep is not None
            rep = self.rep_proj(mid_rep) * mf
            return y_hat_1, rep
        return y_hat_1

    def sample_rollout(
        self,
        z_llm: Tensor,
        mu_anchor: Tensor,
        mask: Tensor,
        *,
        noise: Tensor | None = None,
        steps: int = 4,
        sigma_body: float | None = None,
        sigma_hand: float | None = None,
        vel_scale: float = 1.0,
        codec: nn.Module | None = None,
        scale: nn.Module | None = None,
        fk: nn.Module | None = None,
        use_feedback: bool = True,
        detach_feedback: bool = True,
    ) -> Tensor:
        """Differentiable K-step Euler rollout with Anisotropic Source Prior, Velocity Scaling, and 3D Feedback."""
        m = mask.to(torch.bool)
        mf = m.float().unsqueeze(-1)
        sb = self.sigma_body if sigma_body is None else float(sigma_body)
        sh = self.sigma_hand if sigma_hand is None else float(sigma_hand)
        if noise is None:
            noise = torch.randn_like(mu_anchor)
        sig_vec = mu_anchor.new_tensor([sb] * 24 + [sh] * 48 + [sb] * 24)
        y = (mu_anchor.float() + noise.float() * sig_vec) * mf

        grid = torch.linspace(0.0, 1.0, int(steps) + 1, device=y.device, dtype=torch.float32)
        bsz = y.shape[0]
        proprio: Tensor | None = None

        for k in range(int(steps)):
            t_cur = grid[k].expand(bsz)
            t_nxt = grid[k + 1]
            dt = t_nxt - grid[k]

            y_hat_1 = self.forward(
                y,
                t_cur,
                t_cur,
                z_llm,
                mu_anchor,
                m,
                proprio_3d=proprio,
                return_rep=False,
            )
            assert isinstance(y_hat_1, Tensor)

            if k == int(steps) - 1:
                if vel_scale != 1.0:
                    y = (y + float(vel_scale) * (y_hat_1 - y)) * mf
                else:
                    y = y_hat_1
            else:
                denom = (1.0 - grid[k]).clamp_min(1e-4)
                v = float(vel_scale) * (y_hat_1 - y) / denom
                y = (y + dt * v) * mf

                # Refresh 3D proprioceptive geometric feedback from current clean proposal y_hat_1
                if use_feedback and codec is not None and scale is not None and fk is not None:
                    prop_src = y_hat_1.detach() if detach_feedback else y_hat_1
                    with torch.set_grad_enabled(not detach_feedback):
                        pose_p = codec.decode(scale.inverse(prop_src, m), m).float()
                        pose_s = pose_p[:, 0::2]  # token rate S
                        j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
                        sl = pose_s.shape[1]
                        proprio = extract_proprioceptive_3d(
                            j76.view(bsz, sl, 76, 3),
                            lh21.view(bsz, sl, 21, 3),
                            rh21.view(bsz, sl, 21, 3),
                            m,
                        )
        return y


def build_part_interpolant(
    y_clean: Tensor,
    mu_anchor: Tensor,
    noise: Tensor,
    tau_body: Tensor,
    tau_hand: Tensor,
    mask: Tensor,
    *,
    sigma_body: float = 0.40,
    sigma_hand: float = 0.70,
) -> Tensor:
    """Construct anisotropic anchor-centered per-articulator linear interpolant y_t."""
    m = mask.float().unsqueeze(-1)
    sig_vec = y_clean.new_tensor([float(sigma_body)] * 24 + [float(sigma_hand)] * 48 + [float(sigma_body)] * 24)
    y0 = mu_anchor.float() + noise.float() * sig_vec
    tb = tau_body.float()[:, None, None]
    th = tau_hand.float()[:, None, None]
    y_b = (1.0 - tb) * y0[..., 0:24] + tb * y_clean[..., 0:24].float()
    y_h = (1.0 - th) * y0[..., 24:72] + th * y_clean[..., 24:72].float()
    y_f = (1.0 - tb) * y0[..., 72:96] + tb * y_clean[..., 72:96].float()
    return torch.cat([y_b, y_h, y_f], dim=-1) * m


def articulated_self_flow_loss(
    flow_head: ArticulatedKinematicFlowHead,
    ema_flow_head: ArticulatedKinematicFlowHead,
    y_clean: Tensor,
    z_llm: Tensor,
    mu_anchor: Tensor,
    mask: Tensor,
    *,
    p_asym: float = 0.35,
    rep_weight: float = 0.15,
    hand_boost: float = 1.35,
    proprio_3d: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute Clean-Sample (x1) Flow Loss + Articulated Self-Flow EMA distillation.

    With probability p_asym per clip in the batch, assigns heterogeneous progress levels
    (tau_body != tau_hand): half the time hands are much noisier than body (forcing lexical handshape
    recovery from Qwen3 text + arm context), half the time body is noisier than hands (forcing
    arm-wrist coordination). The EMA teacher evaluates the uniform cleaner view t_clean = max(tb, th)
    and distills intermediate features into the student.
    """
    dev = y_clean.device
    bsz = y_clean.shape[0]
    m = mask.to(torch.bool)
    mf = m.float()
    denom = mf.sum(dim=1).clamp_min(1.0)

    # Sample base progress t in [0, 0.98] (t=0 noisy prior, t=1 clean)
    t_high = torch.rand(bsz, device=dev) * 0.96  # cleaner view
    t_low = torch.rand(bsz, device=dev) * t_high  # noisier view (0 <= t_low <= t_high)

    is_asym = torch.rand(bsz, device=dev) < float(p_asym)
    noise_hands_more = torch.rand(bsz, device=dev) < 0.65  # 65% emphasize hand recovery from text+body

    tau_body = torch.where(is_asym & (~noise_hands_more), t_low, t_high)
    tau_hand = torch.where(is_asym & noise_hands_more, t_low, t_high)

    noise = torch.randn_like(y_clean)
    y_t_student = build_part_interpolant(
        y_clean,
        mu_anchor.detach(),
        noise,
        tau_body,
        tau_hand,
        m,
        sigma_body=flow_head.sigma_body,
        sigma_hand=flow_head.sigma_hand,
    )
    y_hat_1, rep_s = flow_head(
        y_t_student,
        tau_body,
        tau_hand,
        z_llm,
        mu_anchor.detach(),
        m,
        proprio_3d=proprio_3d,
        return_rep=True,
    )

    # Part-weighted clean-sample L2 loss on manifold (DirectMotion H3)
    err_sq = (y_hat_1 - y_clean.float()).square()
    w = y_clean.new_tensor([1.0] * 24 + [float(hand_boost)] * 48 + [0.65] * 24)
    per_tok = (err_sq * w).sum(dim=-1) / w.sum()
    loss_x1 = ((per_tok * mf).sum(dim=1) / denom).mean()

    # Velocity consistency (gentle smoothness across adjacent tokens)
    if y_clean.shape[1] > 1:
        pm = (m[:, 1:] & m[:, :-1]).float()
        dv_err = ((y_hat_1[:, 1:] - y_hat_1[:, :-1]) - (y_clean[:, 1:].float() - y_clean[:, :-1].float())).square()
        dv_tok = (dv_err * w).sum(dim=-1) / w.sum()
        loss_vel = ((dv_tok * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)).mean()
    else:
        loss_vel = loss_x1.new_zeros(())

    # EMA Teacher Self-Flow distillation at uniform cleaner progress t_high
    if rep_weight > 0.0:
        with torch.no_grad():
            y_t_teacher = build_part_interpolant(
                y_clean,
                mu_anchor.detach(),
                noise,
                t_high,
                t_high,
                m,
                sigma_body=flow_head.sigma_body,
                sigma_hand=flow_head.sigma_hand,
            )
            _, rep_t = ema_flow_head(
                y_t_teacher,
                t_high,
                t_high,
                z_llm.detach(),
                mu_anchor.detach(),
                m,
                proprio_3d=proprio_3d,
                return_rep=True,
            )
        cos = F.cosine_similarity(rep_s, rep_t.detach(), dim=-1)  # [B, S]
        loss_rep = (((1.0 - cos) * mf).sum(dim=1) / denom).mean()
    else:
        loss_rep = loss_x1.new_zeros(())

    total = loss_x1 + 0.35 * loss_vel + float(rep_weight) * loss_rep
    return {
        "total": total,
        "x1": loss_x1,
        "vel": loss_vel,
        "self_flow": loss_rep,
        "y_hat_1": y_hat_1,
    }
