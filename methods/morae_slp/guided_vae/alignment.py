"""VA-VAE-style guidance of a trainable codec by a frozen frame encoder ("guided VAE").

The codec (``latent.kind`` vae or ae) learns its encoder, compressor and decoder by
reconstruction. ``method.align`` adds the vision foundation (VF) loss of VA-VAE
(Yao et al., CVPR 2025, Sec. 3.2) to the codec loss. A linear map W (latent_dim -> guide width)
projects the posterior mean z_t of every frame. The guide is a frozen frame encoder that sees the
same clean clip and returns the generative features f_t = LN(sum of its last blocks), which the
compact latent of SignRAE also reads.

  L_mcos = mean_t ReLU(1 - m1 - cos(W z_t, f_t))                         (valid frames)
  L_mdms = mean_clip mean_{i,j} ReLU(|cos(W z_i, W z_j) - cos(f_i, f_j)| - m2)  (valid pairs)
  L      = L_rec + beta KL + w_hyper * w_adaptive * (L_mcos + L_mdms)
  w_adaptive = ||d L_rec / d theta|| / (||d (L_mcos + L_mdms) / d theta|| + 1e-4)

theta is the last codec layer that produces the latent (the compressor head), as VA-VAE uses
the last encoder layer. w_adaptive is detached and is computed only on training updates.

Guide sources (``align.target``):
  jepa    the EMA teacher of a Sign-JEPA checkpoint (``align.teacher``)
  random  the same encoder architecture, randomly initialised with ``align.random_seed``
          (control: does alignment help because of what Sign-JEPA learned, or only as a
          regulariser?)

The guide and the projection are training-time modules. They are not part of ``ae.pt``, so the
flow stage, the diagnostics and the sampler load a guided codec exactly like a plain VAE.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..core.data import POSE_DIM, valid_frames, with_velocity
from ..core.jepa import FrameEncoder, frame_features
from ..core.layers import init_weights, masked_mean

TARGETS = ("jepa", "random")
DEFAULTS = {
    "weight": 0.0,          # w_hyper; 0 disables the guidance (VA-VAE: 0.1)
    "target": "jepa",
    "teacher": None,        # jepa.pt for target jepa
    "random_seed": 0,       # initialisation of the random guide
    "cos_margin": 0.5,      # m1 (VA-VAE)
    "dist_margin": 0.25,    # m2 (VA-VAE)
    "adaptive": True,       # VA-VAE adaptive weight
    "max_adaptive": 1.0e8,  # clamp of the adaptive weight (VA-VAE implementation)
}


def align_config(hp: dict) -> dict | None:
    """Validated ``method.align`` with defaults, or None when the guidance is off."""
    raw = hp.get("align") or {}
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown method.align keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **raw}
    weight = float(cfg["weight"])
    if weight < 0:
        raise ValueError("method.align.weight must be nonnegative")
    if weight == 0:
        return None
    if cfg["target"] not in TARGETS:
        raise ValueError(f"method.align.target must be one of {TARGETS}")
    if cfg["target"] == "jepa" and not cfg["teacher"]:
        raise ValueError("method.align.target=jepa needs method.align.teacher (a jepa.pt)")
    if not 0 <= float(cfg["cos_margin"]) < 2 or float(cfg["dist_margin"]) < 0:
        raise ValueError("method.align margins must satisfy 0 <= cos_margin < 2, dist_margin >= 0")
    if float(cfg["max_adaptive"]) <= 0:
        raise ValueError("method.align.max_adaptive must be positive")
    kind = (hp.get("latent") or {}).get("kind")
    if kind not in ("ae", "vae"):
        raise ValueError("method.align needs a codec that trains its encoder (latent.kind ae or vae)")
    return {**cfg, "weight": weight, "cos_margin": float(cfg["cos_margin"]),
            "dist_margin": float(cfg["dist_margin"]), "random_seed": int(cfg["random_seed"]),
            "max_adaptive": float(cfg["max_adaptive"]), "adaptive": bool(cfg["adaptive"])}


class GuideEncoder(nn.Module):
    """A frozen frame encoder that returns the generative features of the clean clip."""

    def __init__(self, encoder: FrameEncoder, input_velocity: bool, feature_layers: int):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.input_velocity = input_velocity
        self.feature_layers = feature_layers
        self.width = encoder.width

    def train(self, mode: bool = True):
        # The guide is a fixed target: dropout-free eval mode at all times.
        return super().train(False)

    @torch.no_grad()
    def forward(self, poses: Tensor, lengths: Tensor) -> Tensor:
        valid = valid_frames(lengths, poses.shape[1])
        u = (with_velocity(poses, lengths) if self.input_velocity
             else poses * valid.unsqueeze(-1))
        _, hidden = self.encoder(u, valid)
        return frame_features(hidden, self.feature_layers).float()


def build_guide(cfg: dict, jepa_cfg: dict, device: torch.device) -> tuple[GuideEncoder, dict]:
    """The frozen guide and a JSON description of its source."""
    if cfg["target"] == "jepa":
        from ..core.stages import load_jepa, resolve

        jepa, arch = load_jepa(cfg["teacher"], torch.device("cpu"))
        encoder = jepa.teacher
        info = {"target": "jepa", "teacher": str(resolve(cfg["teacher"]))}
    else:
        arch = {k: jepa_cfg[k] for k in ("width", "depth", "heads", "mlp_ratio",
                                         "input_velocity", "feature_layers")}
        in_dim = POSE_DIM * (2 if arch["input_velocity"] else 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["random_seed"])
            encoder = FrameEncoder(in_dim, arch["width"], arch["depth"], arch["heads"],
                                   arch["mlp_ratio"])
            init_weights(encoder)
        info = {"target": "random", "random_seed": cfg["random_seed"]}
    guide = GuideEncoder(encoder, arch["input_velocity"], arch["feature_layers"]).to(device)
    return guide, {**info, "width": guide.width, "feature_layers": arch["feature_layers"]}


def vf_losses(projected: Tensor, target: Tensor, valid: Tensor, cos_margin: float,
              dist_margin: float) -> tuple[Tensor, Tensor]:
    """Marginal cosine and marginal distance-matrix similarity losses of VA-VAE.

    projected, target: [B, T, C]; valid: [B, T]. The distance matrix compares frames of the
    same clip only (the analogue of the token pairs of one image)."""
    p = F.normalize(projected.float(), dim=-1)
    f = F.normalize(target.float(), dim=-1)
    cos = (p * f).sum(-1)
    l_cos = masked_mean(F.relu(1.0 - cos_margin - cos), valid)
    pair = valid[:, :, None] & valid[:, None, :]
    diff = (torch.einsum("btc,bsc->bts", p, p) - torch.einsum("btc,bsc->bts", f, f)).abs()
    per_pair = F.relu(diff - dist_margin) * pair
    counts = pair.sum((1, 2))
    has = counts > 0
    per_clip = per_pair.sum((1, 2)) / counts.clamp_min(1)
    l_dist = per_clip[has].mean() if bool(has.any()) else per_pair.sum() * 0.0
    return l_cos, l_dist


def adaptive_weight(rec: Tensor, align: Tensor, parameter: Tensor, maximum: float) -> Tensor:
    """||grad rec|| / (||grad align|| + 1e-4) at ``parameter``, clamped and detached."""
    g_rec, = torch.autograd.grad(rec, parameter, retain_graph=True, allow_unused=True)
    g_align, = torch.autograd.grad(align, parameter, retain_graph=True, allow_unused=True)
    if g_rec is None or g_align is None:
        raise RuntimeError("The adaptive weight needs both losses to depend on the parameter")
    weight = g_rec.float().norm() / (g_align.float().norm() + 1e-4)
    return weight.clamp(0.0, maximum).detach()


class AlignmentHead(nn.Module):
    """Projection W plus the frozen guide; computes the weighted VF loss of one microbatch."""

    def __init__(self, cfg: dict, latent_dim: int, guide: GuideEncoder, info: dict):
        super().__init__()
        self.cfg = cfg
        self.info = info
        self.guide = guide
        self.proj = nn.Linear(latent_dim, guide.width)
        init_weights(self.proj)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.proj.parameters())

    def forward(self, mean: Tensor, poses: Tensor, lengths: Tensor, valid: Tensor
                ) -> tuple[Tensor, Tensor]:
        target = self.guide(poses, lengths)
        return vf_losses(self.proj(mean.float()), target, valid, self.cfg["cos_margin"],
                         self.cfg["dist_margin"])

    def loss(self, space, rec: Tensor, mean: Tensor, poses: Tensor, lengths: Tensor,
             valid: Tensor) -> dict[str, Tensor]:
        """Weighted VF loss and its parts. The adaptive weight is computed on training updates
        (gradients enabled) at the compressor head; evaluation reports the unit weight."""
        l_cos, l_dist = self(mean, poses, lengths, valid)
        vf = l_cos + l_dist
        if self.cfg["adaptive"] and torch.is_grad_enabled() and vf.requires_grad:
            lam = adaptive_weight(rec, vf, space.compressor.head.weight,
                                  self.cfg["max_adaptive"])
        else:
            lam = vf.new_ones(())
        weight = self.cfg["weight"] * lam
        return {"align_loss": weight * vf, "align_cos": l_cos.detach(),
                "align_dist": l_dist.detach(), "align_lambda": lam.detach()}
