"""Part-wise teacher guidance (A_p, G_p, V_c), adaptive grad-norm balancing, and SIGNTOK text alignment.

Implements:
  - docs/proposal11_motion_alignment/04_codec.md §4 (A_p, G_p, V_c, adaptive w, lambda schedule)
  - docs/proposal11_motion_alignment/06_experiments.md §3 (SIGNTOK-inspired text alignment T)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.text import masked_text_mean, normalize_sentence_text

GROUP_NAMES: tuple[str, ...] = ("body", "lhand", "rhand", "coord")


def _safe_l2_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    """n(v) = v / max(||v||_2, 1e-6) in FP32."""
    xf = x.float()
    return xf / xf.norm(dim=-1, keepdim=True).clamp_min(eps)


def guide_lambda_schedule(
    step: int,
    *,
    start: int = 2000,
    ramp_end: int = 6000,
    target_weight: float = 0.1,
) -> float:
    """Linear ramp from 0 at ``start`` to ``target_weight`` at ``ramp_end``."""
    if target_weight <= 0.0 or step < start:
        return 0.0
    if ramp_end <= start or step >= ramp_end:
        return float(target_weight)
    frac = (step - start) / float(ramp_end - start)
    return float(target_weight) * frac


def sample_temporal_pairs(
    valid_len: int,
    max_pairs: int = 64,
    *,
    near_max_gap: int = 4,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None]:
    """Sample within-clip off-diagonal pairs (i < j): half near (1..4), half far (>=5).

    Returns ``(near_pairs, far_pairs)`` where each element is ``(idx_i, idx_j)`` or ``None``
    if that distance group has no valid pairs.
    """
    if valid_len < 2 or max_pairs < 2:
        return None, None
    half = max_pairs // 2
    idx = torch.arange(valid_len, device=device)
    ii, jj = torch.meshgrid(idx, idx, indexing="ij")
    gap = jj - ii
    near_mask = (gap >= 1) & (gap <= near_max_gap)
    far_mask = gap > near_max_gap

    def _pick(mask_2d: Tensor, quota: int) -> tuple[Tensor, Tensor] | None:
        coords = torch.nonzero(mask_2d, as_tuple=False)  # [N, 2]
        n = int(coords.shape[0])
        if n == 0:
            return None
        if n > quota:
            perm = torch.randperm(n, device=device, generator=generator)[:quota]
            coords = coords[perm]
        return coords[:, 0], coords[:, 1]

    return _pick(near_mask, half), _pick(far_mask, max_pairs - half)


def _align_temporal_grid(student: Tensor, teacher: Tensor, mask_s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Align student [B, S_s, D_s] and teacher [B, S_t, D_t] by mean-pooling whichever is denser."""
    s_s = student.shape[1]
    s_t = teacher.shape[1]
    if s_s == s_t:
        return student, teacher, mask_s
    if s_s > s_t and s_s % s_t == 0:
        ratio = s_s // s_t
        st_p = student.reshape(student.shape[0], s_t, ratio, student.shape[-1]).mean(dim=2)
        m_p = mask_s.reshape(mask_s.shape[0], s_t, ratio).all(dim=2)
        return st_p, teacher, m_p
    if s_t > s_s and s_t % s_s == 0:
        ratio = s_t // s_s
        te_p = teacher.reshape(teacher.shape[0], s_s, ratio, teacher.shape[-1]).mean(dim=2)
        return student, te_p, mask_s
    raise ValueError(f"Incompatible student/teacher token lengths: {s_s} vs {s_t}")


_PAIR_TABLE_CACHE: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor]] = {}


def _get_pair_tables_cpu(vlen: int, near_max_gap: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    key = (vlen, near_max_gap)
    hit = _PAIR_TABLE_CACHE.get(key)
    if hit is not None:
        return hit
    empty = torch.empty(0, dtype=torch.long)
    ni_parts, nj_parts = [], []
    for g in range(1, min(near_max_gap, vlen - 1) + 1):
        ii = torch.arange(vlen - g, dtype=torch.long)
        ni_parts.append(ii)
        nj_parts.append(ii + g)
    ni = torch.cat(ni_parts) if ni_parts else empty
    nj = torch.cat(nj_parts) if nj_parts else empty

    if vlen > near_max_gap + 1:
        idx = torch.arange(vlen, dtype=torch.long)
        ii, jj = torch.meshgrid(idx, idx, indexing="ij")
        mask_f = (jj - ii) > near_max_gap
        fi = ii[mask_f].contiguous()
        fj = jj[mask_f].contiguous()
    else:
        fi, fj = empty, empty

    res = (ni, nj, fi, fj)
    if len(_PAIR_TABLE_CACHE) < 512:
        _PAIR_TABLE_CACHE[key] = res
    return res


def _sample_packed_pairs_cpu(
    lengths_cpu: list[int],
    clip_ok_cpu: list[bool],
    max_pairs: int = 64,
    near_max_gap: int = 4,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Sample within-clip off-diagonal pairs on CPU and return packed (b, i, j) index tensors.

    Produces the exact same near (1..4) / far (>=5) pair sampling distribution as
    ``sample_temporal_pairs`` while eliminating per-clip CUDA-CPU synchronizations.
    """
    bsz = len(lengths_cpu)
    half = max_pairs // 2
    far_quota = max_pairs - half
    gen_cpu = generator if (generator is not None and generator.device.type == "cpu") else None

    near_b, near_i, near_j = [], [], []
    far_b, far_i, far_j = [], [], []
    near_cnt = torch.zeros(bsz, dtype=torch.float32)
    far_cnt = torch.zeros(bsz, dtype=torch.float32)

    for b in range(bsz):
        vlen = lengths_cpu[b]
        if not clip_ok_cpu[b] or vlen < 2 or max_pairs < 2:
            continue
        ni, nj, fi, fj = _get_pair_tables_cpu(vlen, near_max_gap)
        n_near = int(ni.numel())
        if n_near > 0:
            if n_near > half:
                perm = torch.randperm(n_near, generator=gen_cpu)[:half]
                ni, nj = ni[perm], nj[perm]
                n_near = half
            near_b.append(torch.full((n_near,), b, dtype=torch.long))
            near_i.append(ni)
            near_j.append(nj)
            near_cnt[b] = float(n_near)

        n_far = int(fi.numel())
        if n_far > 0:
            if n_far > far_quota:
                perm = torch.randperm(n_far, generator=gen_cpu)[:far_quota]
                fi, fj = fi[perm], fj[perm]
                n_far = far_quota
            far_b.append(torch.full((n_far,), b, dtype=torch.long))
            far_i.append(fi)
            far_j.append(fj)
            far_cnt[b] = float(n_far)

    empty = torch.empty(0, dtype=torch.long)
    return {
        "near_b": torch.cat(near_b) if near_b else empty,
        "near_i": torch.cat(near_i) if near_i else empty,
        "near_j": torch.cat(near_j) if near_j else empty,
        "near_cnt": near_cnt,
        "far_b": torch.cat(far_b) if far_b else empty,
        "far_i": torch.cat(far_i) if far_i else empty,
        "far_j": torch.cat(far_j) if far_j else empty,
        "far_cnt": far_cnt,
    }


class PartGuidanceLoss(nn.Module):
    """Part-wise alignment A_p, direct-latent relational G_p, and temporal direction V_c.

    L_guide = 0.20*(A_b + 0.5*G_b) + 0.25*(A_l + 0.5*G_l)
            + 0.25*(A_r + 0.5*G_r) + 0.30*(G_c + 0.5*V_c [+ coord_align_weight*A_c])
    When any group is disabled, weights of active groups are renormalized to sum to 1.
    Fully vectorized across clips for high GPU throughput with zero per-clip CUDA syncs.
    """

    def __init__(
        self,
        z_dims: dict[str, int],
        teacher_dims: dict[str, int],
        *,
        group_weights: Sequence[float] = (0.20, 0.25, 0.25, 0.30),
        active_groups: Sequence[bool] = (True, True, True, True),
        margin_align: float = 0.0,
        margin_rel: float = 0.0,
        pairs_per_clip: int = 64,
        coord_align_weight: float = 0.0,
        vel_norm_floor: float = 1e-4,
    ):
        super().__init__()
        if len(group_weights) != 4 or len(active_groups) != 4:
            raise ValueError("group_weights and active_groups must have length 4")
        self.margin_align = float(margin_align)
        self.margin_rel = float(margin_rel)
        self.pairs_per_clip = int(pairs_per_clip)
        self.coord_align_weight = float(coord_align_weight)
        self.vel_norm_floor = float(vel_norm_floor)

        raw_weights = {
            name: (float(w) if (on and name in teacher_dims and z_dims.get(name, 0) > 0) else 0.0)
            for name, w, on in zip(GROUP_NAMES, group_weights, active_groups, strict=True)
        }
        w_sum = sum(raw_weights.values())
        self.weights: dict[str, float] = (
            {k: v / w_sum for k, v in raw_weights.items()} if w_sum > 0.0 else {k: 0.0 for k in GROUP_NAMES}
        )

        # Bias-free linear projectors P_p: d_p -> d_teacher_p (discarded after training)
        self.projectors = nn.ModuleDict()
        for name in GROUP_NAMES:
            if self.weights[name] > 0.0:
                self.projectors[name] = nn.Linear(z_dims[name], teacher_dims[name], bias=False)

    @property
    def enabled(self) -> bool:
        return any(w > 0.0 for w in self.weights.values())

    def forward(
        self,
        z_parts: dict[str, Tensor],
        teacher_feats: dict[str, Tensor],
        token_mask: Tensor,
        *,
        teacher_stats: Any = None,
        teacher_valid: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        device = token_mask.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if not self.enabled:
            return {"loss": zero, "l_guide": zero}

        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            m_base = token_mask.to(torch.bool)
            bsz = m_base.shape[0]
            clip_ok = (
                torch.ones(bsz, dtype=torch.bool, device=device)
                if teacher_valid is None
                else teacher_valid.to(device=device, dtype=torch.bool)
            )
            clip_ok_cpu = clip_ok.detach().cpu().tolist()

            # Pre-sample the SAME packed pair set Omega per grid length across all teacher groups
            cached_pairs: dict[int, dict[str, Tensor]] = {}

            def _get_pairs_for_mask(m_grid: Tensor) -> dict[str, Tensor]:
                s_len = int(m_grid.shape[1])
                if s_len not in cached_pairs:
                    lens_cpu = m_grid.sum(dim=1).detach().cpu().tolist()
                    packed_cpu = _sample_packed_pairs_cpu(
                        lens_cpu,
                        clip_ok_cpu,
                        max_pairs=self.pairs_per_clip,
                        generator=generator,
                    )
                    cached_pairs[s_len] = {
                        k: v.to(device=device, non_blocking=True) for k, v in packed_cpu.items()
                    }
                return cached_pairs[s_len]

            total = zero
            logs: dict[str, Tensor] = {}

            for name in GROUP_NAMES:
                w = self.weights[name]
                if w <= 0.0 or name not in teacher_feats or name not in z_parts:
                    continue

                z_p, f_p, m_g = _align_temporal_grid(
                    z_parts[name].float(), teacher_feats[name].float(), m_base
                )
                if teacher_stats is not None and name in teacher_stats.mean:
                    f_p = teacher_stats.standardize(name, f_p)
                    active_ch = teacher_stats.active_mask[name].to(device=device)
                else:
                    active_ch = torch.ones(f_p.shape[-1], dtype=torch.bool, device=device)

                if not active_ch.any():
                    continue

                f_act = f_p[..., active_ch]
                proj_full = self.projectors[name](z_p)
                proj_act = proj_full[..., active_ch]

                # 1. Vectorized relational G_p directly on latent z_p (no projector!)
                packed = _get_pairs_for_mask(m_g)
                z_unit = _safe_l2_normalize(z_p)
                f_unit = _safe_l2_normalize(f_act)

                clip_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
                clip_viol_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
                clip_groups = torch.zeros(bsz, device=device, dtype=torch.float32)

                for prefix in ("near", "far"):
                    b_idx = packed[f"{prefix}_b"]
                    cnt = packed[f"{prefix}_cnt"]
                    if b_idx.numel() == 0:
                        continue
                    i_idx = packed[f"{prefix}_i"]
                    j_idx = packed[f"{prefix}_j"]
                    sim_z = (z_unit[b_idx, i_idx] * z_unit[b_idx, j_idx]).sum(dim=-1)
                    sim_f = (f_unit[b_idx, i_idx] * f_unit[b_idx, j_idx]).sum(dim=-1)
                    raw_diff = (sim_z - sim_f).abs() - self.margin_rel
                    hinge = F.relu(raw_diff)
                    viol = (raw_diff > 0).float()

                    grp_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
                    grp_sum.index_add_(0, b_idx, hinge)
                    grp_v = torch.zeros(bsz, device=device, dtype=torch.float32)
                    grp_v.index_add_(0, b_idx, viol)

                    has_g = cnt > 0
                    clip_sum = clip_sum + torch.where(has_g, grp_sum / cnt.clamp_min(1.0), torch.zeros_like(cnt))
                    clip_viol_sum = clip_viol_sum + torch.where(has_g, grp_v / cnt.clamp_min(1.0), torch.zeros_like(cnt))
                    clip_groups = clip_groups + has_g.float()

                valid_g = clip_groups > 0
                if valid_g.any():
                    g_loss = (clip_sum[valid_g] / clip_groups[valid_g]).mean()
                    g_viol = (clip_viol_sum[valid_g] / clip_groups[valid_g]).mean()
                else:
                    g_loss = zero
                    g_viol = zero
                logs[f"g_{name}"] = g_loss
                logs[f"g_viol_{name}"] = g_viol

                # 2. Vectorized pointwise cosine alignment A_p
                need_align = (name != "coord") or (self.coord_align_weight > 0.0)
                a_loss = zero
                if need_align:
                    p_unit = _safe_l2_normalize(proj_act)
                    cos_sim = (p_unit * f_unit).sum(dim=-1)  # [B, S]
                    raw_a = (1.0 - cos_sim) - self.margin_align
                    hinge_a = F.relu(raw_a)
                    valid_m = (m_g & clip_ok.unsqueeze(1)).float()  # [B, S]
                    counts_a = valid_m.sum(dim=1)
                    has_a = counts_a > 0
                    if has_a.any():
                        a_loss = ((hinge_a * valid_m).sum(dim=1)[has_a] / counts_a[has_a]).mean()
                        a_viol = (((raw_a > 0).float() * valid_m).sum(dim=1)[has_a] / counts_a[has_a]).mean()
                    else:
                        a_loss = zero
                        a_viol = zero
                    logs[f"a_{name}"] = a_loss
                    logs[f"a_viol_{name}"] = a_viol

                # 3. Vectorized temporal direction alignment V_c for coordination group
                if name == "coord":
                    v_loss = zero
                    if z_p.shape[1] > 1:
                        dz = z_p[:, 1:] - z_p[:, :-1]
                        df = f_p[:, 1:] - f_p[:, :-1]
                        dm = m_g[:, 1:] & m_g[:, :-1]
                        df_act = df[..., active_ch]
                        dp_act = self.projectors[name](dz)[..., active_ch]
                        df_norm = df_act.norm(dim=-1)
                        v_valid = (dm & (df_norm >= self.vel_norm_floor) & clip_ok.unsqueeze(1)).float()
                        counts_v = v_valid.sum(dim=1)
                        has_v = counts_v > 0
                        if has_v.any():
                            dp_unit = _safe_l2_normalize(dp_act)
                            df_unit = _safe_l2_normalize(df_act)
                            v_err = 1.0 - (dp_unit * df_unit).sum(dim=-1)
                            v_loss = ((v_err * v_valid).sum(dim=1)[has_v] / counts_v[has_v]).mean()
                    logs["v_coord"] = v_loss
                    group_loss = g_loss + 0.5 * v_loss + self.coord_align_weight * a_loss
                else:
                    group_loss = a_loss + 0.5 * g_loss

                logs[f"guide_{name}"] = group_loss
                total = total + w * group_loss

            logs["loss"] = total
            logs["l_guide"] = total
            return logs


class AdaptiveGuideWeight:
    """Adaptive gradient-norm ratio w = stopgrad(clip(||grad_z L_rec|| / (||grad_z L_guide|| + 1e-6), 0.1, 10)).

    Updates every ``interval`` steps with EMA ``ema`` (0.9), initialized from the first measurement.
    Also reports per-group gradient cosine similarity between L_rec and L_guide.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        interval: int = 20,
        clip_min: float = 0.1,
        clip_max: float = 10.0,
        ema: float = 0.9,
    ):
        self.enabled = bool(enabled)
        self.interval = max(1, int(interval))
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.ema = float(ema)
        self.value: float = 1.0
        self._initialized: bool = False
        self.last_group_cosines: dict[str, float] = {}

    def should_measure(self, step: int) -> bool:
        if not self.enabled:
            return False
        if not self._initialized:
            return True
        return (step % self.interval) == 0

    def measure_and_update(
        self,
        l_rec: Tensor,
        l_guide: Tensor,
        z_clean: Tensor,
        z_slices: dict[str, slice] | None = None,
    ) -> float:
        """Compute FP32 gradient ratio wrt clean latent z (or VAE mean mu) with retain_graph=True."""
        if not self.enabled:
            return 1.0
        if not z_clean.requires_grad or not l_guide.requires_grad or float(l_guide.detach().item()) == 0.0:
            return self.value

        g_rec = torch.autograd.grad(
            l_rec.float(), z_clean, retain_graph=True, allow_unused=True
        )[0]
        g_guide = torch.autograd.grad(
            l_guide.float(), z_clean, retain_graph=True, allow_unused=True
        )[0]
        if g_rec is None or g_guide is None:
            return self.value

        g_rec_f = g_rec.detach().float()
        g_guide_f = g_guide.detach().float()
        n_rec = g_rec_f.norm().item()
        n_guide = g_guide_f.norm().item()
        if math.isfinite(n_rec) and math.isfinite(n_guide):
            ratio = n_rec / (n_guide + 1e-6)
            clipped = min(self.clip_max, max(self.clip_min, ratio))
            if not self._initialized:
                self.value = clipped
                self._initialized = True
            else:
                self.value = self.ema * self.value + (1.0 - self.ema) * clipped

        # Diagnostic per-group gradient cosine similarity
        self.last_group_cosines = {}
        if z_slices is not None:
            for name, slc in z_slices.items():
                gr = g_rec_f[..., slc].reshape(-1)
                gg = g_guide_f[..., slc].reshape(-1)
                denom = gr.norm().item() * gg.norm().item()
                self.last_group_cosines[name] = float((gr * gg).sum().item() / denom) if denom > 1e-12 else 0.0

        return self.value


class SigntokTextAlignmentLoss(nn.Module):
    """SIGNTOK-inspired sentence + bidirectional word text-alignment control (T, 06_experiments.md §3).

    - Sentence head: Linear(D -> 512) -> GELU -> Linear(512 -> text_dim) on masked mean latent.
      Combines cosine alignment with multi-positive symmetric InfoNCE (tau=0.07) merging identical
      NFC-normalized sentences within the same language.
    - Word alignment: 8-frame windows (stride 4 or 8) over latent tokens compared via bidirectional
      max-cosine against projected mBART input embeddings (excluding special/punct/stop pieces),
      with a learned null vector on the window->token side.
    """

    def __init__(
        self,
        latent_dim: int,
        text_dim: int,
        *,
        codec_stride: int = 2,
        sentence_weight: float = 0.05,
        word_weight: float = 0.02,
        temperature: float = 0.07,
        window_frames: int = 8,
        window_stride: int = 4,
        contrastive_words: bool = False,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.text_dim = int(text_dim)
        self.codec_stride = int(codec_stride)
        self.sentence_weight = float(sentence_weight)
        self.word_weight = float(word_weight)
        self.temperature = float(temperature)
        self.contrastive_words = contrastive_words
        self.window_tokens = max(1, int(window_frames) // self.codec_stride)
        self.window_step = max(1, int(window_stride) // self.codec_stride)

        self.sentence_head = nn.Sequential(
            nn.Linear(self.latent_dim, 512),
            nn.GELU(),
            nn.Linear(512, self.text_dim),
        )
        self.word_proj = nn.Linear(self.text_dim, self.latent_dim, bias=False)
        self.null_word = nn.Parameter(torch.randn(self.latent_dim) * 0.02)

    def _sentence_loss(
        self,
        z_clean: Tensor,
        token_mask: Tensor,
        text_tokens: Tensor,
        text_mask: Tensor,
        texts: Sequence[str],
        lang_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        w_m = token_mask.float().unsqueeze(-1)
        z_mean = (z_clean.float() * w_m).sum(dim=1) / w_m.sum(dim=1).clamp_min(1.0)
        z_sent = _safe_l2_normalize(self.sentence_head(z_mean))
        t_sent = _safe_l2_normalize(masked_text_mean(text_tokens, text_mask))

        # Direct paired cosine loss
        cos_loss = (1.0 - (z_sent * t_sent).sum(dim=-1)).mean()

        # Multi-positive symmetric InfoNCE (same normalized sentence + same language)
        bsz = z_sent.shape[0]
        if bsz < 2:
            return cos_loss, cos_loss.new_zeros(())

        norm_keys = [
            (int(lang_ids[i].item()), normalize_sentence_text(texts[i])) for i in range(bsz)
        ]
        pos_mask = torch.zeros((bsz, bsz), dtype=torch.bool, device=z_sent.device)
        for i in range(bsz):
            for j in range(bsz):
                if norm_keys[i] == norm_keys[j]:
                    pos_mask[i, j] = True

        # Need at least one negative per row to compute InfoNCE
        has_neg = (~pos_mask).any(dim=1)
        if not has_neg.all():
            return cos_loss, cos_loss.new_zeros(())

        logits = (z_sent @ t_sent.T) / self.temperature  # [B, B]
        pos_f = pos_mask.float()
        log_prob_m2t = F.log_softmax(logits, dim=1)
        log_prob_t2m = F.log_softmax(logits.T, dim=1)
        loss_m2t = -((log_prob_m2t * pos_f).sum(dim=1) / pos_f.sum(dim=1).clamp_min(1.0)).mean()
        loss_t2m = -((log_prob_t2m * pos_f).sum(dim=1) / pos_f.sum(dim=1).clamp_min(1.0)).mean()
        nce = 0.5 * (loss_m2t + loss_t2m)
        return cos_loss, nce

    def _window_nce(
        self,
        z: Tensor,
        valid: Tensor,
        embeddings: Tensor,
        content: Tensor,
        texts: Sequence[str],
        languages: Tensor,
    ) -> Tensor:
        """SIGNTOK-style late interaction with same-sentence positives and a null match."""
        keep = valid.any(1) & content.any(1)
        idx = keep.nonzero().flatten()
        if len(idx) < 2:
            return z.sum() * 0
        labels = [(lang, normalize_sentence_text(text))
                  for lang, text in zip(languages.tolist(), texts, strict=True)]
        labels = [labels[i] for i in idx.tolist()]
        if len(set(labels)) == 1:
            return z.sum() * 0
        positive = z.new_tensor([[a == b for b in labels] for a in labels], dtype=torch.float32)
        positive = positive / positive.sum(1, keepdim=True)
        # A final partial window is included for clips shorter than one window.
        k, stride = self.window_tokens, self.window_step
        m = valid[idx].unsqueeze(-1)
        pad = max(0, k - valid.shape[1])
        z_pad = F.pad(z[idx].float() * m, (0, 0, 0, pad))
        windows = _safe_l2_normalize(z_pad.unfold(1, k, stride).sum(-1))
        lengths = m.sum(1).squeeze(-1)
        counts = 1 + (lengths - k).clamp_min(0) // stride
        win_mask = torch.arange(windows.shape[1], device=z.device)[None] < counts[:, None]
        words = _safe_l2_normalize(self.word_proj(embeddings[idx].float()))
        null = windows @ _safe_l2_normalize(self.null_word)
        word_mask = content[idx]
        sims = torch.einsum("bwd,cld->bcwl", windows, words)
        best_window = sims.masked_fill(~win_mask[:, None, :, None], -1e4).amax(2)
        best_word = sims.masked_fill(~word_mask[None, :, None, :], -1e4).amax(3)
        t2m = (best_window * word_mask[None]).sum(-1) / word_mask.sum(-1)[None]
        m2t = (torch.maximum(best_word, null[:, None]) * win_mask[:, None]).sum(-1) / counts[:, None]

        def nce(scores: Tensor) -> Tensor:
            log_prob = F.log_softmax(scores / self.temperature, dim=1)
            return -(positive * log_prob).sum(1).mean()

        return (nce(t2m) + nce(t2m.T) + nce(m2t) + nce(m2t.T)) / 4

    def _word_loss(
        self,
        z_clean: Tensor,
        token_mask: Tensor,
        text_input_emb: Tensor,
        content_mask: Tensor,
    ) -> Tensor:
        bsz = z_clean.shape[0]
        null_vec = _safe_l2_normalize(self.null_word.unsqueeze(0))  # [1, D]
        row_losses: list[Tensor] = []

        for b in range(bsz):
            cm = content_mask[b].to(torch.bool)
            if not cm.any():
                continue
            s_len = int(token_mask[b].sum().item())
            if s_len == 0:
                continue

            # Build latent windows over valid tokens
            zb = z_clean[b, :s_len].float()
            if s_len <= self.window_tokens:
                win_vecs = zb.mean(dim=0, keepdim=True)
            else:
                starts = list(range(0, s_len - self.window_tokens + 1, self.window_step))
                if not starts:
                    starts = [0]
                win_vecs = torch.stack(
                    [zb[st : st + self.window_tokens].mean(dim=0) for st in starts], dim=0
                )
            w_unit = _safe_l2_normalize(win_vecs)  # [W, D]

            tok_emb = self.word_proj(text_input_emb[b, cm].float())  # [K, D]
            t_unit = _safe_l2_normalize(tok_emb)  # [K, D]

            sim = w_unit @ t_unit.T  # [W, K]
            # Direction 1: each content token -> max cosine across windows
            tok_to_win = (1.0 - sim.max(dim=0).values).mean()
            # Direction 2: each window -> max cosine across [content tokens, null]
            sim_with_null = torch.cat([sim, w_unit @ null_vec.T], dim=1)  # [W, K+1]
            win_to_tok = (1.0 - sim_with_null.max(dim=1).values).mean()
            row_losses.append(0.5 * (tok_to_win + win_to_tok))

        if not row_losses:
            return z_clean.new_zeros((), dtype=torch.float32)
        return torch.stack(row_losses).mean()

    def forward(
        self,
        z_clean: Tensor,
        token_mask: Tensor,
        text_tokens: Tensor,
        text_input_emb: Tensor,
        text_mask: Tensor,
        content_mask: Tensor,
        texts: Sequence[str],
        lang_ids: Tensor,
    ) -> dict[str, Tensor]:
        device_type = z_clean.device.type if z_clean.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            l_cos, l_nce = self._sentence_loss(
                z_clean, token_mask, text_tokens, text_mask, texts, lang_ids
            )
            l_sent = 0.5 * (l_cos + l_nce)
            if self.contrastive_words:
                l_word = self._window_nce(
                    z_clean, token_mask, text_input_emb, content_mask, texts, lang_ids
                )
            else:
                l_word = self._word_loss(z_clean, token_mask, text_input_emb, content_mask)
            total = self.sentence_weight * l_sent + self.word_weight * l_word
            return {
                "loss": total,
                "l_text": total,
                "l_text_sent_cos": l_cos,
                "l_text_sent_nce": l_nce,
                "l_text_word": l_word,
            }
