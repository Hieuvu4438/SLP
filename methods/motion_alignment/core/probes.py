"""Representation diagnostics and statistical tests (02_teachers, 04_codec, 05_flow, 06_experiments).

Note: These are diagnostic analysis probes (spectrum, noise sensitivity, text predictability,
part intervention leakage, motion-motion retrieval, paired bootstrap), NOT benchmark metrics.
Official SLP benchmark metrics remain exclusively in ``slp.evaluation.metrics``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..a4_latent_flow.flow import LatentFlowDiT, LatentStandardizer, sample_flow_pair
from .codec.layers import zero_pad
from .data.pose import BODY_SLICE, FACE_SLICE, LHAND_SLICE, RHAND_SLICE
from .teachers.adapters import build_derangement


def compute_latent_spectrum(
    sequences: Sequence[Tensor],
    *,
    std_floor: float = 0.01,
) -> dict[str, Any]:
    """FP64 latent covariance spectrum and temporal smoothness diagnostics (05_flow.md §1).

    Computes:
      - eigenvalues (descending)
      - effective rank r = exp(-sum p_i log p_i)
      - percentile ratio lambda_95 / max(lambda_5, 1e-6)
      - top-10 energy fraction
      - number of channels below ``std_floor``
      - temporal roughness mean(||Delta y||^2) / D
    """
    mats = [s.detach().cpu().numpy().astype(np.float64) for s in sequences if len(s) > 0]
    if not mats:
        raise ValueError("sequences must contain at least one non-empty sequence")
    all_tok = np.concatenate(mats, axis=0)  # [N, D]
    if all_tok.shape[0] < 2:
        raise ValueError("Need at least 2 tokens to compute covariance")
    dim = all_tok.shape[1]

    cov = np.cov(all_tok, rowvar=False).reshape(dim, dim)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    total_var = float(eigvals.sum())
    if total_var > 0.0:
        p = eigvals / total_var
        p_pos = p[p > 1e-30]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        top10_energy = float(eigvals[: min(10, dim)].sum() / total_var)
    else:
        eff_rank = 0.0
        top10_energy = 0.0

    lam95 = float(np.percentile(eigvals, 95))
    lam05 = float(np.percentile(eigvals, 5))
    ratio_95_05 = lam95 / max(lam05, 1e-6)
    ch_std = all_tok.std(axis=0)
    n_floored = int((ch_std < std_floor).sum())

    deltas = [np.diff(m, axis=0) for m in mats if len(m) > 1]
    if deltas:
        d_all = np.concatenate(deltas, axis=0)
        temporal_roughness = float(np.mean(np.sum(d_all**2, axis=-1)) / dim)
    else:
        temporal_roughness = 0.0

    return {
        "eigenvalues": eigvals,
        "effective_rank": eff_rank,
        "lambda_95_over_5": float(ratio_95_05),
        "top10_energy": top10_energy,
        "num_floored_channels": n_floored,
        "temporal_roughness": temporal_roughness,
    }


@torch.no_grad()
def decoder_noise_sensitivity(
    codec: nn.Module,
    standardizer: LatentStandardizer,
    z_clean: Tensor,
    token_mask: Tensor,
    *,
    sigmas: Sequence[float] = (0.01, 0.05, 0.10),
    fk: nn.Module | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Add standardized Gaussian noise to each latent group and measure pose / FK sensitivity (05_flow.md §1)."""
    codec.eval()
    dev = z_clean.device
    m = token_mask.to(torch.bool)
    fmask = m.unsqueeze(-1).expand(m.shape[0], m.shape[1], int(codec.stride)).reshape(m.shape[0], -1)  # type: ignore[arg-type]

    y_clean = standardizer.transform(z_clean, m)
    pose_clean = codec.decode(z_clean, m)
    fk_clean = fk(pose_clean[fmask], normalised=True, chunk=32) if fk is not None else None

    z_slices = dict(getattr(codec, "z_slices", {"all": slice(0, z_clean.shape[-1])}))
    groups = {**z_slices, "all": slice(0, z_clean.shape[-1])}
    gen = torch.Generator(device=dev).manual_seed(seed)

    results: dict[str, float] = {}
    for gname, slc in groups.items():
        for sigma in sigmas:
            y_pert = y_clean.clone()
            noise = torch.randn(y_clean[..., slc].shape, device=dev, generator=gen, dtype=y_clean.dtype) * float(sigma)
            y_pert[..., slc] = y_pert[..., slc] + noise
            z_pert = standardizer.inverse(zero_pad(y_pert, m), m)
            pose_pert = codec.decode(z_pert, m)

            pose_diff = (pose_pert[fmask] - pose_clean[fmask]).square().mean().sqrt().item()
            results[f"pose_rms_{gname}_s{sigma:g}"] = float(pose_diff)
            if fk is not None and fk_clean is not None:
                fk_pert = fk(pose_pert[fmask], normalised=True, chunk=32)
                j_err = (fk_pert[0] - fk_clean[0]).norm(dim=-1).mean().item()
                h_err = 0.5 * (
                    (fk_pert[1] - fk_clean[1]).norm(dim=-1).mean().item()
                    + (fk_pert[2] - fk_clean[2]).norm(dim=-1).mean().item()
                )
                results[f"fk_joint_m_{gname}_s{sigma:g}"] = float(j_err)
                results[f"fk_hand_m_{gname}_s{sigma:g}"] = float(h_err)
    return results


@torch.no_grad()
def text_shuffle_predictability(
    flow: LatentFlowDiT,
    y: Tensor,
    token_mask: Tensor,
    text_tokens: Tensor,
    text_mask: Tensor,
    lang_ids: Tensor,
    *,
    t_values: Sequence[float] = (0.25, 0.50, 0.75),
    prediction: str = "velocity",
    source_std: float = 1.0,
    z_slices: dict[str, slice] | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Compute Q_p(t) = 1 - MSE_{p,paired} / (MSE_{p,shuffled} + 1e-8) (05_flow.md §1)."""
    flow.eval()
    bsz = y.shape[0]
    dev = y.device
    m = token_mask.to(torch.bool)
    slices = dict(z_slices) if z_slices is not None else {"all": slice(0, y.shape[-1])}
    if "all" not in slices:
        slices["all"] = slice(0, y.shape[-1])

    # Within-language derangement (fallback to batch derangement if only 1 clip in a language)
    rng = np.random.default_rng(seed)
    perm = np.arange(bsz)
    by_lang: dict[int, list[int]] = {}
    for b in range(bsz):
        by_lang.setdefault(int(lang_ids[b].item()), []).append(b)
    for idxs in by_lang.values():
        if len(idxs) >= 2:
            d = build_derangement(len(idxs), rng)
            for s_i, d_i in zip(idxs, d, strict=True):
                perm[s_i] = idxs[int(d_i)]
    if bsz >= 2 and np.all(perm == np.arange(bsz)):
        perm = build_derangement(bsz, rng)
    perm_t = torch.from_numpy(perm).to(device=dev, dtype=torch.long)

    shuf_tokens = text_tokens[perm_t]
    shuf_mask = text_mask[perm_t]
    gen = torch.Generator(device=dev).manual_seed(seed + 7)
    eps = zero_pad(torch.randn(y.shape, device=dev, dtype=torch.float32, generator=gen) * float(source_std), m)

    out: dict[str, float] = {}
    model_dtype = flow.in_proj.weight.dtype
    for tv in t_values:
        t_vec = torch.full((bsz,), float(tv), device=dev, dtype=torch.float32)
        x_t, _, _ = sample_flow_pair(y, m, source_std=source_std, t=t_vec, eps=eps)

        p_pair = flow(x_t.to(dtype=model_dtype), t_vec, text_tokens, text_mask, lang_ids, m).float()
        p_shuf = flow(x_t.to(dtype=model_dtype), t_vec, shuf_tokens, shuf_mask, lang_ids, m).float()
        if prediction == "velocity":
            y_pair = x_t + (1.0 - float(tv)) * p_pair
            y_shuf = x_t + (1.0 - float(tv)) * p_shuf
        else:
            y_pair, y_shuf = p_pair, p_shuf

        for gname, slc in slices.items():
            mse_p = (y_pair[..., slc][m] - y.float()[..., slc][m]).square().mean().item()
            mse_s = (y_shuf[..., slc][m] - y.float()[..., slc][m]).square().mean().item()
            q_val = 1.0 - mse_p / (mse_s + 1e-8)
            out[f"Q_{gname}_t{tv:.2f}"] = float(q_val)
    return out


def pc_band_substitution(
    z_true: Tensor,
    z_pred: Tensor,
    pca_mean: Tensor,
    pca_components: Tensor,
    band: tuple[int, int],
) -> Tensor:
    """Replace principal-component band [lo, hi) of ``z_true`` with ``z_pred`` (05_flow.md §1).

    ``pca_components``: [D, D] orthonormal rows (top PCs first).
    """
    lo, hi = int(band[0]), int(band[1])
    mu = pca_mean.to(device=z_true.device, dtype=torch.float32)
    comp = pca_components.to(device=z_true.device, dtype=torch.float32)  # [D, D]
    c_true = (z_true.float() - mu) @ comp.T
    c_pred = (z_pred.float() - mu) @ comp.T
    c_mix = c_true.clone()
    c_mix[..., lo:hi] = c_pred[..., lo:hi]
    return (c_mix @ comp + mu).to(dtype=z_true.dtype)


@torch.no_grad()
def part_intervention_leakage(
    codec: nn.Module,
    x: Tensor,
    frame_mask: Tensor,
    *,
    train_latent_mean: Tensor | None = None,
) -> dict[str, float]:
    """Measure part-isolation & bottleneck sensitivity via input-hold and latent-mean replacement."""
    codec.eval()
    m = frame_mask.to(torch.bool)
    base_out = codec(x, m, sample_posterior=False)
    z0 = base_out.enc.mu
    r0 = base_out.recon
    tm = base_out.enc.token_mask

    metrics: dict[str, float] = {}
    # 1. Input intervention: freeze body / lhand / rhand at frame 0
    for name, slc in (("hold_body", BODY_SLICE), ("hold_lhand", LHAND_SLICE), ("hold_rhand", RHAND_SLICE)):
        x_int = x.clone()
        x_int[:, :, slc] = x[:, 0:1, slc]
        enc_int = codec.encode(x_int, m, sample_posterior=False)
        for gname, g_slc in getattr(codec, "z_slices", {"all": slice(0, z0.shape[-1])}).items():
            ref = z0[..., g_slc][tm]
            diff = enc_int.mu[..., g_slc][tm] - ref
            rms_ref = ref.square().mean().sqrt().item()
            rms_diff = diff.square().mean().sqrt().item()
            metrics[f"{name}_delta_z_{gname}"] = float(rms_diff / max(rms_ref, 1e-8))

    # 2. Latent intervention: replace one latent group with train mean (or batch mean)
    fill = (
        train_latent_mean.to(device=z0.device, dtype=z0.dtype)
        if train_latent_mean is not None
        else z0[tm].mean(dim=0)
    )
    for gname, g_slc in getattr(codec, "z_slices", {"all": slice(0, z0.shape[-1])}).items():
        z_rep = z0.clone()
        z_rep[..., g_slc] = fill[g_slc].view(1, 1, -1)
        r_rep = codec.decode(zero_pad(z_rep, tm), tm)
        for rname, r_slc in (("body", BODY_SLICE), ("lhand", LHAND_SLICE), ("rhand", RHAND_SLICE), ("face", FACE_SLICE)):
            delta = (r_rep[..., r_slc][m] - r0[..., r_slc][m]).square().mean().sqrt().item()
            metrics[f"mean_z_{gname}_delta_out_{rname}"] = float(delta)
    return metrics


@torch.no_grad()
def cross_signer_retrieval(
    seqs_a: Sequence[Tensor],
    seqs_b: Sequence[Tensor],
    *,
    bins: Sequence[int] = (1, 4),
) -> dict[str, float]:
    """Bidirectional bank-centered cosine R@1 / R@5 retrieval (02_teachers.md §4, 07_audit.md §7)."""
    if len(seqs_a) != len(seqs_b) or len(seqs_a) < 2:
        raise ValueError("Need paired sequence lists of equal length >= 2")

    results: dict[str, float] = {}
    for n_bins in bins:
        def _pool(seqs: Sequence[Tensor]) -> Tensor:
            rows = []
            for s in seqs:
                t = s.detach().float().transpose(0, 1).unsqueeze(0)  # [1, D, T]
                v = F.adaptive_avg_pool1d(t, int(n_bins))[0].transpose(0, 1).reshape(-1)
                rows.append(v)
            return torch.stack(rows, dim=0)

        va, vb = _pool(seqs_a), _pool(seqs_b)
        r1_hits = 0
        r5_hits = 0
        total_q = 0
        for q, bank in ((va, vb), (vb, va)):
            center = bank.mean(dim=0, keepdim=True)
            scores = F.normalize(q - center, dim=-1) @ F.normalize(bank - center, dim=-1).T
            ranks = (scores > scores.diag().unsqueeze(1)).sum(dim=1) + 1
            r1_hits += int((ranks <= 1).sum().item())
            r5_hits += int((ranks <= 5).sum().item())
            total_q += int(q.shape[0])
        results[f"r1_bins{n_bins}"] = 100.0 * r1_hits / total_q
        results[f"r5_bins{n_bins}"] = 100.0 * r5_hits / total_q
        results[f"hits1_bins{n_bins}"] = float(r1_hits)
        results[f"total_bins{n_bins}"] = float(total_q)
    return results


def paired_ratio_bootstrap(
    cand_by_corpus: dict[str, np.ndarray],
    base_by_corpus: dict[str, np.ndarray],
    *,
    clusters_by_corpus: dict[str, Sequence[Any]] | None = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Two-level paired cluster bootstrap of macro hand-JPE ratio (06_experiments.md §4).

    ``cand_by_corpus[d]`` and ``base_by_corpus[d]`` have shape ``[S_seeds, N_d]``.
    Resamples training seeds with replacement, then clusters within each corpus with replacement,
    using identical indices for candidate and baseline.
    """
    corpora = sorted(cand_by_corpus.keys())
    if set(corpora) != set(base_by_corpus.keys()) or not corpora:
        raise ValueError("Candidate and baseline must share the same non-empty corpus keys")

    n_seeds = int(np.asarray(cand_by_corpus[corpora[0]]).shape[0])
    # Pre-aggregate per-cluster sums and counts per corpus: [S_seeds, C_d]
    c_sums: dict[str, np.ndarray] = {}
    b_sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    point_ratios: list[float] = []

    for d in corpora:
        c_arr = np.asarray(cand_by_corpus[d], dtype=np.float64)
        b_arr = np.asarray(base_by_corpus[d], dtype=np.float64)
        if c_arr.shape != b_arr.shape or c_arr.ndim != 2 or c_arr.shape[0] != n_seeds:
            raise ValueError(f"Corpus {d!r} arrays must both be [S_seeds, N_d]")
        n_items = c_arr.shape[1]
        labels = (
            np.arange(n_items)
            if clusters_by_corpus is None or d not in clusters_by_corpus
            else np.asarray(clusters_by_corpus[d])
        )
        _, inv = np.unique(labels, return_inverse=True)
        n_clust = int(inv.max()) + 1
        cs = np.zeros((n_seeds, n_clust), dtype=np.float64)
        bs = np.zeros((n_seeds, n_clust), dtype=np.float64)
        for s in range(n_seeds):
            np.add.at(cs[s], inv, c_arr[s])
            np.add.at(bs[s], inv, b_arr[s])
        cnt = np.bincount(inv, minlength=n_clust).astype(np.float64)
        c_sums[d], b_sums[d], counts[d] = cs, bs, cnt
        point_ratios.append(float(np.mean(c_arr.mean(axis=1) / np.maximum(b_arr.mean(axis=1), 1e-12))))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        s_picks = rng.integers(0, n_seeds, size=n_seeds)
        ratios_d = []
        for d in corpora:
            n_c = len(counts[d])
            c_picks = rng.integers(0, n_c, size=n_c)
            c_tot = c_sums[d][s_picks][:, c_picks].sum(axis=1)
            b_tot = b_sums[d][s_picks][:, c_picks].sum(axis=1)
            ratios_d.append(float(np.mean(c_tot / np.maximum(b_tot, 1e-12))))
        boot_vals[b_idx] = float(np.mean(ratios_d))

    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return {
        "macro_ratio": float(np.mean(point_ratios)),
        "ci_2_5": float(lo),
        "ci_97_5": float(hi),
        "delta_pct": float((np.mean(point_ratios) - 1.0) * 100.0),
    }
