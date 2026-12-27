"""Metric implementations. ONE implementation per metric, shared by all
methods. Each metric: fn(predictions, targets) -> float.
Placeholder metrics below - replace/extend for the actual domain, and add a
unit test for each new metric in tests/test_metrics.py."""

from __future__ import annotations

from typing import Callable

import numpy as np

try:
    from numba import njit
except ImportError:  # The reference NumPy implementation works without Numba.
    njit = None


def accuracy(preds, targets) -> float:
    preds, targets = np.asarray(preds), np.asarray(targets)
    return float((preds == targets).mean())


def macro_f1(preds, targets) -> float:
    preds, targets = np.asarray(preds), np.asarray(targets)
    f1s = []
    for c in np.unique(targets):
        tp = np.sum((preds == c) & (targets == c))
        fp = np.sum((preds == c) & (targets != c))
        fn = np.sum((preds != c) & (targets == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


# ---------------------------------------------------------------------------
# Sign Language Production metrics (SOKE / MaDiS protocol + calibrated variants)
#
# Predictions/targets are lists of per-sequence joint arrays [T, J, 3] (already
# forward-kinematised and restricted to one body part). Lengths may differ
# between prediction and target. Joint 0 of each array is the alignment root
# (pelvis for body, wrist for hands), as in SOKE/MaDiS.
# ---------------------------------------------------------------------------


def _pairwise_jpe(gen: np.ndarray, ref: np.ndarray, align_idx: int = 0) -> np.ndarray:
    """[Tg, Tr] mean joint position error after root-translation alignment."""
    gen = np.asarray(gen, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    g = gen - gen[:, align_idx:align_idx + 1]
    r = ref - ref[:, align_idx:align_idx + 1]
    diff = g[:, None] - r[None]
    return np.sqrt((diff ** 2).sum(-1)).mean(-1)


def dtw_cost(cost: np.ndarray) -> tuple[float, int]:
    """Exact DTW on a cost matrix. Returns (accumulated cost, warping-path length)."""
    cost = np.asarray(cost, dtype=np.float64)
    if _fast_dtw_cost is not None and cost.ndim == 2 and cost.size and np.isfinite(cost).all():
        return _fast_dtw_cost(np.ascontiguousarray(cost))
    value, length, _ = _dtw(cost, trace=False)
    return value, length


def _dtw_cost_rows(cost: np.ndarray) -> tuple[float, int]:
    """Row-buffered form of the same recursion and diagonal/up/left tie break."""
    r, c = cost.shape
    prev = np.full(c + 1, np.inf)
    row = np.full(c + 1, np.inf)
    prev_len = np.zeros(c + 1, dtype=np.int64)
    row_len = np.zeros(c + 1, dtype=np.int64)
    prev[0] = 0.
    for i in range(r):
        for j in range(1, c + 1):
            best = prev[j - 1]
            length = prev_len[j - 1]
            if prev[j] < best:
                best = prev[j]
                length = prev_len[j]
            if row[j - 1] < best:
                best = row[j - 1]
                length = row_len[j - 1]
            row[j] = cost[i, j - 1] + best
            row_len[j] = length + 1
        prev, row = row, prev
        prev_len, row_len = row_len, prev_len
        row[0] = np.inf
    return prev[c], prev_len[c]


_fast_dtw_cost = njit(_dtw_cost_rows) if njit is not None else None


def dtw_path(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the minimum-cost DTW path, with the same tie breaks as dtw_cost."""
    _, length, parents = _dtw(cost, trace=True)
    gen, ref = np.empty(length, dtype=int), np.empty(length, dtype=int)
    i, j = parents.shape
    for k in range(length - 1, -1, -1):
        gen[k], ref[k] = i - 1, j - 1
        step = parents[i - 1, j - 1]
        i -= step != 2
        j -= step != 1
    return gen, ref


def _dtw(cost: np.ndarray, trace: bool):
    cost = np.asarray(cost, dtype=np.float64)
    r, c = cost.shape
    if r == 0 or c == 0:
        raise ValueError("DTW inputs must contain at least one frame")
    acc = np.full((r + 1, c + 1), np.inf)
    ln = np.zeros((r + 1, c + 1))
    acc[0, 0] = 0.0
    parents = np.empty((r, c), dtype=np.uint8) if trace else None
    for d in range(2, r + c + 1):
        i = np.arange(max(1, d - c), min(r, d - 1) + 1)
        j = d - i
        cand = np.stack([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
        lens = np.stack([ln[i - 1, j - 1], ln[i - 1, j], ln[i, j - 1]])
        best = cand.argmin(0)
        acc[i, j] = cost[i - 1, j - 1] + cand[best, np.arange(len(i))]
        ln[i, j] = lens[best, np.arange(len(i))] + 1
        if parents is not None:
            parents[i - 1, j - 1] = best
    return float(acc[r, c]), int(ln[r, c]), parents


def articulatory_geometry_scores(pred: np.ndarray, target: np.ndarray,
                                 train_std: np.ndarray) -> dict[str, float]:
    """Shared-path and normalized-progress errors on the 96-D signing descriptor."""
    from scipy.spatial.distance import cdist

    pred, target, train_std = map(np.asarray, (pred, target, train_std))
    if any(x.ndim != 2 or x.shape[1] != 96 or len(x) == 0 for x in (pred, target)):
        raise ValueError("Expected non-empty 96-D frame descriptors")
    if train_std.shape != (96,) or np.any(train_std <= 0):
        raise ValueError("Expected positive train scales for the 96-D descriptor")
    groups = (slice(0, 6), slice(6, 18), slice(18, 48))
    cost = np.mean([cdist(pred[:, g] / train_std[g], target[:, g] / train_std[g])
                    / np.sqrt(len(train_std[g])) for g in groups], axis=0)
    pi, ti = dtw_path(cost)
    time = np.rint(np.linspace(0, len(pred) - 1, len(target))).astype(int)

    def errors(a, b):
        origin, delta = (a - b)[:, :3], (a - b)[:, 3:6] / 2
        wrists = np.stack((origin - delta, origin + delta), axis=1)
        na, nb = a[:, [9, 10, 11, 15, 16, 17]], b[:, [9, 10, 11, 15, 16, 17]]
        na, nb = na.reshape(-1, 2, 3), nb.reshape(-1, 2, 3)
        norm = np.linalg.norm(na, axis=-1) * np.linalg.norm(nb, axis=-1)
        cosine = (na * nb).sum(-1) / np.maximum(norm, 1e-8)
        return {
            "wrist_cm": float(100 * np.linalg.norm(wrists, axis=-1).mean()),
            "finger_cm": float(100 * np.linalg.norm((a - b)[:, 18:48].reshape(-1, 3), axis=-1).mean()),
            "palm_deg": float(np.degrees(np.arccos(cosine.clip(-1, 1))).mean()),
            "bimanual_cm": float(100 * np.abs(a[:, 48:73] - b[:, 48:73]).mean()),
            "face_mae": float((np.abs(a[:, 83:] - b[:, 83:]) / train_std[83:]).mean()),
        }

    return {**{f"dtw_{k}": v for k, v in errors(pred[pi], target[ti]).items()},
            **{f"progress_{k}": v for k, v in errors(pred[time], target).items()}}



def dtw_jpe(preds, targets) -> float:
    """SOKE/MaDiS DTW-JPE: accumulated DTW cost, averaged over sequences (paper-compatible)."""
    return float(np.mean([dtw_cost(_pairwise_jpe(p, t))[0] for p, t in zip(preds, targets)]))


def dtw_jpe_norm(preds, targets) -> float:
    """Calibrated DTW-JPE: accumulated cost divided by warping-path length (per-step error, m)."""
    vals = []
    for p, t in zip(preds, targets):
        a, n = dtw_cost(_pairwise_jpe(p, t))
        vals.append(a / n)
    return float(np.mean(vals))


def _ngrams(seq, n):
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def sibleu_unigram(preds, targets) -> float:
    """MaDiS released-code SiBLEU: corpus unigram clipped precision x brevity penalty
    over sign-token IDs (order-insensitive). preds/targets: lists of token-id lists."""
    from collections import Counter
    overlap = hyp = ref = 0
    for p, t in zip(preds, targets):
        overlap += sum((Counter(p) & Counter(t)).values())
        hyp += len(p)
        ref += len(t)
    if hyp == 0:
        return 0.0
    bp = 1.0 if hyp > ref else float(np.exp(1 - ref / hyp))
    return 100.0 * bp * overlap / hyp


def sibleu4(preds, targets) -> float:
    """Order-sensitive corpus BLEU-4 over sign-token IDs (uniform weights, no smoothing)."""
    from collections import Counter
    match = np.zeros(4)
    total = np.zeros(4)
    hyp = ref = 0
    for p, t in zip(preds, targets):
        hyp += len(p)
        ref += len(t)
        for n in range(1, 5):
            pc, tc = Counter(_ngrams(p, n)), Counter(_ngrams(t, n))
            match[n - 1] += sum((pc & tc).values())
            total[n - 1] += max(len(p) - n + 1, 0)
    if hyp == 0 or np.any(match == 0):
        return 0.0
    bp = 1.0 if hyp > ref else float(np.exp(1 - ref / hyp))
    return 100.0 * bp * float(np.exp(np.mean(np.log(match / total))))


# ---------------------------------------------------------------------------
# SOKE text-to-sign protocol on SOKE 133-D feature sequences (normalised, SOKE stats).
#
# Mirrors SOKE mGPT/metrics/t2m.py (+ dtw.py, human_models.rigid_align):
#   DTW-JPE    : per frame pair, translate the generated skeleton so its root joint
#                (pelvis for body/all, wrist for hands) coincides with the reference,
#                mean L2 over the part's joints; DTW accumulated cost per sequence.
#   DTW-PA-JPE : same, but with a similarity (Procrustes, scale+rotation+translation)
#                alignment of the generated skeleton to the reference first.
#   body  : alignment on all SMPL-X joints, error on SOKE's 12 upper-body joints
#   hand  : 21 regressed joints per hand; reported "hand" = mean(left, right)
#   all   : all 144 SMPL-X output joints (body, hands, face keypoints)
# Values are averaged over sequences (paper unit: accumulated metres).
# ---------------------------------------------------------------------------


def _procrustes_pairwise(gen, ref):
    """Align every generated frame to every reference frame (SOKE rigid_align).

    gen [Tg,N,3], ref [Tr,N,3] torch tensors -> aligned generated points [Tg,Tr,N,3]."""
    import torch

    n = gen.shape[1]
    mg, mr = gen.mean(1, keepdim=True), ref.mean(1, keepdim=True)
    a, b = gen - mg, ref - mr
    H = torch.einsum("inc,jnd->ijcd", a, b) / n
    U, S, Vh = torch.linalg.svd(H)
    R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    neg = torch.linalg.det(R) < 0
    if neg.any():
        S = S.clone()
        Vh = Vh.clone()
        S[..., -1] = torch.where(neg, -S[..., -1], S[..., -1])
        Vh[..., 2, :] = torch.where(neg[..., None], -Vh[..., 2, :], Vh[..., 2, :])
        R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    var = a.var(1, unbiased=False).sum(-1)  # [Tg]
    c = S.sum(-1) / var[:, None]  # [Tg,Tr]
    cR = c[..., None, None] * R
    t = mr[None, :, 0, :] - torch.einsum("ijcd,id->ijc", cR, mg[:, 0, :])
    return torch.einsum("ijcd,ind->ijnc", cR, a + mg) + t[:, :, None, :]


def pairwise_part_cost(gen, ref, wanted=None, align: str = "root", chunk: int = 32):
    """[Tg,Tr] SOKE frame-pair cost. align='root' (joint 0) or 'procrustes' (all joints)."""
    import torch

    gen = torch.as_tensor(gen, dtype=torch.float64)
    ref = torch.as_tensor(ref, dtype=torch.float64, device=gen.device)
    rows = []
    for s in range(0, gen.shape[0], chunk):
        g = gen[s:s + chunk]
        if align == "root":
            x = g[:, None] - g[:, None, :1] + ref[None, :, :1]
            x = x.expand(-1, ref.shape[0], -1, -1)
        elif align == "procrustes":
            x = _procrustes_pairwise(g, ref)
        else:
            raise ValueError(align)
        y = ref[None].expand_as(x)
        if wanted is not None:
            x, y = x[:, :, wanted], y[:, :, wanted]
        rows.append(torch.sqrt(((x - y) ** 2).sum(-1)).mean(-1))
    return torch.cat(rows, 0).cpu().numpy()


_SOKE_CACHE: dict = {}


def soke_protocol_scores(preds, targets, *, path_normalized=False) -> dict[str, np.ndarray]:
    """Per-sequence SOKE DTW scores for normalised 133-D preds/targets (cached per call set)."""
    key = (id(preds), id(targets), path_normalized)
    hit = _SOKE_CACHE.get(key)
    if hit is not None and hit[0] is preds and hit[1] is targets:
        return hit[2]
    from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

    fk = default_fk()
    out = {f"{m}_{p}": [] for m in ("jpe", "pa") for p in ("all", "body", "lhand", "rhand")}
    out["pa_body_ua"] = []
    if path_normalized:
        out.update({f"{k}_per_step": [] for k in tuple(out)})

    def add(name, cost):
        total, steps = dtw_cost(cost)
        out[name].append(total)
        if path_normalized:
            out[f"{name}_per_step"].append(total / steps)

    for p, t in zip(preds, targets):
        p, t = np.asarray(p), np.asarray(t)
        if p.ndim != 2 or p.shape[-1] != 133 or len(p) == 0:
            raise ValueError(f"SOKE protocol expects non-empty [T,133] sequences, got {p.shape}")
        gj, gl, gr = fk(p)
        rj, rl, rr = fk(t)
        for m, align in (("jpe", "root"), ("pa", "procrustes")):
            add(f"{m}_all", pairwise_part_cost(gj, rj, None, align))
            add(f"{m}_body", pairwise_part_cost(gj, rj, UPPER_BODY_IDX, align))
            add(f"{m}_lhand", pairwise_part_cost(gl, rl, None, align))
            add(f"{m}_rhand", pairwise_part_cost(gr, rr, None, align))
        # Variant: Procrustes fitted on the 12 upper-body joints themselves (SOKE's released code
        # fits it on all joints, which gives PA > JPE for body, unlike every published table).
        ub = list(UPPER_BODY_IDX)
        add("pa_body_ua", pairwise_part_cost(gj[:, ub], rj[:, ub], None, "procrustes"))
    res = {k: np.asarray(v) for k, v in out.items()}
    _SOKE_CACHE.clear()
    _SOKE_CACHE[key] = (preds, targets, res)
    return res


def _soke(metric: str, part: str) -> Callable:
    def fn(preds, targets) -> float:
        s = soke_protocol_scores(preds, targets)
        if part == "hand":
            return float(np.mean((s[f"{metric}_lhand"] + s[f"{metric}_rhand"]) / 2))
        return float(np.mean(s[f"{metric}_{part}"]))
    fn.__name__ = f"soke_dtw_{'pa_' if metric == 'pa' else ''}jpe_{part}"
    return fn


soke_dtw_jpe_all = _soke("jpe", "all")
soke_dtw_jpe_body = _soke("jpe", "body")
soke_dtw_jpe_hand = _soke("jpe", "hand")
soke_dtw_pa_jpe_all = _soke("pa", "all")
soke_dtw_pa_jpe_body = _soke("pa", "body")
soke_dtw_pa_jpe_hand = _soke("pa", "hand")
soke_dtw_pa_jpe_body_ua = _soke("pa", "body_ua")


# ---------------------------------------------------------------------------
# Calibration metrics for DTW-based SLP evaluation (docs/proposal7, M1-M2 + statistics)
#
# DTW-JPE rewards regression to the mean pose (shrinking a prediction towards the mean improves
# it), so every DTW comparison is reported with:
#   M2  kinematic ratios: predicted / reference low-pass speed and acceleration of the evaluated
#       points (body: 12 upper-body points relative to the pelvis; hands: 2 x 21 wrist-relative
#       points), after a Gaussian temporal low-pass that removes the fitting jitter of the GT;
#   M1  text-motion retrieval (R-precision in batches of 32, Frechet distance) on the embeddings
#       of an evaluator trained on the train split;
#   a matched-speed comparison against the "shrink-to-mean" frontier of a reference model, with
#       paired bootstrap confidence intervals over sequences.
# ---------------------------------------------------------------------------


def lowpass_kinematics(points, sigma: float = 2.0) -> tuple[float, float]:
    """Mean speed |dp| and acceleration |d^2 p| per frame of points [T,P,3] after a Gaussian
    temporal low-pass (std ``sigma`` frames, 'nearest' borders). Units of the input per frame."""
    from scipy.ndimage import gaussian_filter1d

    x = np.asarray(points, dtype=np.float64)
    if sigma > 0 and len(x) > 1:
        x = gaussian_filter1d(x, sigma, axis=0, mode="nearest")
    v = np.diff(x, axis=0)
    speed = float(np.linalg.norm(v, axis=-1).mean()) if len(v) else 0.0
    a = np.diff(v, axis=0)
    accel = float(np.linalg.norm(a, axis=-1).mean()) if len(a) else 0.0
    return speed, accel


_KIN_CACHE: dict = {}


def soke_kinematics(seqs, sigma: float = 2.0) -> dict[str, np.ndarray]:
    """Per-sequence low-pass speed / acceleration (metres per frame) of normalised 133-D sequences:
    {body,hand}_{speed,accel}. Body: UPPER_BODY_IDX relative to the pelvis; hand: both hands
    relative to their wrists (SOKE hand regressor). Cached for the last sequence list."""
    key = (id(seqs), float(sigma))
    hit = _KIN_CACHE.get(key)
    if hit is not None and hit[0] is seqs:
        return hit[1]
    from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

    fk = default_fk()
    out = {k: [] for k in ("body_speed", "body_accel", "hand_speed", "hand_accel")}
    for x in seqs:
        joints, left, right = (a.cpu().numpy() for a in fk(np.asarray(x)))
        body = joints[:, UPPER_BODY_IDX] - joints[:, :1]
        hand = np.concatenate([left - left[:, :1], right - right[:, :1]], 1)
        for part, pts in (("body", body), ("hand", hand)):
            sp, ac = lowpass_kinematics(pts, sigma)
            out[f"{part}_speed"].append(sp)
            out[f"{part}_accel"].append(ac)
    res = {k: np.asarray(v) for k, v in out.items()}
    if len(_KIN_CACHE) > 4:
        _KIN_CACHE.clear()
    _KIN_CACHE[key] = (seqs, res)
    return res


def _kin_ratio(stat: str) -> Callable:
    def fn(preds, targets) -> float:
        """Predicted / reference mean (M2); 1 = reference dynamics, < 1 = damped (mean regression)."""
        return float(soke_kinematics(preds)[stat].mean() / max(soke_kinematics(targets)[stat].mean(), 1e-12))
    fn.__name__ = f"soke_{stat.split('_')[1]}_ratio_{stat.split('_')[0]}"
    return fn


soke_speed_ratio_body = _kin_ratio("body_speed")
soke_speed_ratio_hand = _kin_ratio("hand_speed")
soke_accel_ratio_body = _kin_ratio("body_accel")
soke_accel_ratio_hand = _kin_ratio("hand_accel")


def r_precision(text_emb, motion_emb, top_k=(1, 2, 3), batch: int = 32, seed: int = 0) -> dict[str, float]:
    """Text-to-motion R-precision (T2M protocol): pairs are shuffled into batches of ``batch``;
    within a batch every text ranks the batch's motions by Euclidean distance between L2-normalised
    embeddings; R@k = fraction whose own motion is in the top k. The last incomplete batch is dropped."""
    t = np.asarray(text_emb, dtype=np.float64)
    m = np.asarray(motion_emb, dtype=np.float64)
    if t.shape != m.shape or len(t) < batch:
        raise ValueError(f"need paired embeddings with at least {batch} rows, got {t.shape} / {m.shape}")
    t = t / np.linalg.norm(t, axis=1, keepdims=True).clip(1e-12)
    m = m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-12)
    idx = np.random.default_rng(seed).permutation(len(t))
    hits = {k: 0 for k in top_k}
    n = 0
    for s in range(0, len(idx) - batch + 1, batch):
        b = idx[s:s + batch]
        d = np.linalg.norm(t[b][:, None] - m[b][None], axis=-1)
        rank = (d < np.diag(d)[:, None]).sum(1)  # motions strictly closer than the paired one
        for k in top_k:
            hits[k] += int((rank < k).sum())
        n += batch
    return {f"R@{k}": hits[k] / n for k in top_k}


def frechet_distance(feats_a, feats_b) -> float:
    """Frechet distance between Gaussians fitted to two embedding sets [N,D] (FID formula)."""
    from scipy import linalg

    a, b = np.asarray(feats_a, np.float64), np.asarray(feats_b, np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(ca @ cb, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(len(ca)) * 1e-6
        covmean = linalg.sqrtm((ca + off) @ (cb + off))
    covmean = covmean.real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.trace(covmean))


def paired_bootstrap_ci(diff, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-sequence paired differences and its percentile bootstrap (1 - alpha) interval."""
    d = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def cluster_bootstrap_ci(diff, clusters=None, n_boot: int = 4000, alpha: float = 0.05,
                         seed: int = 0) -> tuple[float, float, float, float]:
    """Mean of per-sequence differences with a cluster bootstrap: whole clusters (e.g. all clips
    of one sentence, CSL-Daily repeats sentences) are resampled together; ``clusters=None`` gives
    the per-sequence bootstrap. Returns (mean, lo, hi, p) with the percentile (1 - alpha)
    interval and the two-sided bootstrap p-value 2 * min(P(mean* <= 0), P(mean* >= 0)) of the
    sign of the mean (clipped to [1 / n_boot, 1])."""
    d = np.asarray(diff, dtype=np.float64)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("diff must be a non-empty 1-D array")
    labels = np.arange(len(d)) if clusters is None else np.asarray(clusters)
    if len(labels) != len(d):
        raise ValueError("clusters must have one label per sequence")
    _, inverse = np.unique(labels, return_inverse=True)
    sums = np.bincount(inverse, weights=d)
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), (n_boot, len(sums)))
    boots = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min(float((boots <= 0).mean()), float((boots >= 0).mean()))
    return float(d.mean()), float(lo), float(hi), float(min(1.0, max(p, 1.0 / n_boot)))


def frontier_effect(arm_scores, arm_speed: float, frontier_scores, frontier_speeds) -> tuple[np.ndarray, bool]:
    """Matched-speed effect of an arm against a reference "shrink-to-mean" frontier.

    frontier_scores [A,N]: per-sequence DTW scores of the reference shrunk by a_1 < ... < a_A;
    frontier_speeds [A]: their dataset speeds (decreasing). The frontier is interpolated linearly at
    the arm's speed (same weights for every sequence) and the per-sequence effect
    arm - frontier(arm_speed) is returned (< 0: better than mere shrinkage). An arm faster than the
    unshrunk reference is compared with the reference itself (conservative) and slower than the
    most-shrunk point with that point; the flag says whether such clamping happened."""
    F = np.asarray(frontier_scores, dtype=np.float64)
    v = np.asarray(frontier_speeds, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] != len(v) or len(v) < 2:
        raise ValueError("frontier_scores must be [A,N] with A = len(frontier_speeds) >= 2")
    order = np.argsort(v)  # increasing speed
    v, F = v[order], F[order]
    clamped = not (v[0] <= arm_speed <= v[-1])
    s = float(np.clip(arm_speed, v[0], v[-1]))
    i = int(np.clip(np.searchsorted(v, s, side="right") - 1, 0, len(v) - 2))
    lam = 0.0 if v[i + 1] == v[i] else (s - v[i]) / (v[i + 1] - v[i])
    front = (1 - lam) * F[i] + lam * F[i + 1]
    return np.asarray(arm_scores, dtype=np.float64) - front, clamped



# ---------------------------------------------------------------------------
# Representation diagnostics for generative latent spaces (methods/morae_slp, MoRAE Sec. 4 / C).
# Analysis helpers, not benchmark metrics: they take feature matrices, not predictions/targets.
# ---------------------------------------------------------------------------


def latent_spectrum(z, floor: float = 1e-3) -> dict:
    """PCA spectrum of vectors z [N, d] (centred, float64 covariance, no eigenvalue floor).

    Returns eigenvalues (descending), kappa = lambda_1 / lambda_d and the number of directions
    below ``floor * lambda_1`` (MoRAE Table S8 protocol)."""
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError(f"need [N, d] vectors with N >= 2, got {x.shape}")
    lam = np.linalg.eigvalsh(np.cov(x, rowvar=False).reshape(x.shape[1], x.shape[1]))[::-1]
    kappa = float(lam[0] / lam[-1]) if lam[-1] > 0 else float("inf")
    return {"eigenvalues": lam, "kappa": kappa, "n_below": int((lam < floor * lam[0]).sum())}


def directional_loadings(z, y) -> tuple[np.ndarray, np.ndarray]:
    """MoRAE Eq. (S1): with q_i the centred PCA projections of z [N, d] (variance lambda_i),
    L_Y(i) = ||Cov(q_i, Y)||^2 / (lambda_i tr Cov(Y)) is the fraction of the variance of the
    target Y [N, k] explained by a linear readout from direction i alone. Returns
    (eigenvalues descending, loadings); the loadings sum to the R^2 of the full linear readout."""
    x = np.asarray(z, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or t.ndim != 2 or len(x) != len(t) or len(x) < 2:
        raise ValueError("need paired [N, d] and [N, k] arrays")
    x = x - x.mean(0)
    t = t - t.mean(0)
    lam, vec = np.linalg.eigh(np.cov(x, rowvar=False).reshape(x.shape[1], x.shape[1]))
    order = np.argsort(lam)[::-1]
    lam, vec = lam[order], vec[:, order]
    q = x @ vec
    cov = q.T @ t / (len(x) - 1)                     # [d, k] Cov(q_i, Y)
    total = np.trace(np.cov(t, rowvar=False).reshape(t.shape[1], t.shape[1]))
    load = (cov ** 2).sum(1) / (np.clip(lam, 1e-300, None) * max(total, 1e-300))
    return lam, load


def multilabel_average_precision(scores, labels) -> float:
    """Macro average precision over the labels that have at least one positive.

    scores, labels: [N, L]; AP of a label = mean precision at the rank of each positive."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    if s.shape != y.shape or s.ndim != 2:
        raise ValueError("scores and labels must both be [N, L]")
    aps = []
    for j in range(y.shape[1]):
        pos = y[:, j]
        if not pos.any():
            continue
        order = np.argsort(-s[:, j], kind="stable")
        hits = pos[order]
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        aps.append(precision[hits].mean())
    if not aps:
        raise ValueError("no label has a positive example")
    return float(np.mean(aps))


# --------------------------------------------------------------------------- back-translation BLEU
def _sacrebleu():
    from sacrebleu.metrics import BLEU

    return BLEU


def bleu_stats(metric, hypothesis, reference):
    """Sufficient statistics of one sentence: ``[sys_len, ref_len, counts(4), totals(4)]``."""
    score = metric.sentence_score(hypothesis, [reference])
    return [score.sys_len, score.ref_len, *score.counts, *score.totals]


def corpus_bleu_from_stats(metric, sums):
    """Corpus BLEU-4 (0-100) from summed sufficient statistics (not a sentence average)."""
    sys_len, ref_len, *counts = map(int, sums)
    return metric.compute_bleu(counts[:4], counts[4:], sys_len, ref_len,
                               smooth_method=metric.smooth_method,
                               smooth_value=metric.smooth_value,
                               effective_order=metric.effective_order).score


def summarize_back_translation(rows, tokenizer):
    """Corpus BLEU-4, chrF and mean log-probability of back-translated rows."""
    from sacrebleu.metrics import CHRF

    bleu_cls = _sacrebleu()
    hyp = [row["hypothesis"] for row in rows]
    refs = [row["reference"] for row in rows]
    bleu = bleu_cls(tokenize=tokenizer)
    values = bleu.corpus_score(hyp, [refs])
    return {"bleu4": values.score, "chrf": CHRF().corpus_score(hyp, [refs]).score,
            "bt_logprob": float(np.mean([row["logprob"] for row in rows])),
            "bleu_signature": str(bleu.get_signature()), "n": len(rows)}


def paired_corpus_bleu(rows_by_seed, labels, tokenizer, samples, seed, *, bleu_cls=None):
    """Paired cluster bootstrap of corpus BLEU-4 differences (candidate minus baseline).

    ``rows_by_seed`` holds ``(baseline_rows, candidate_rows)`` per training seed, aligned with
    ``labels`` (one cluster ID per row).  Each resample sums n-gram statistics per cluster and
    recomputes corpus BLEU, so the interval is for corpus BLEU, not a sentence average.
    """
    bleu_cls = bleu_cls or _sacrebleu()
    metric = bleu_cls(tokenize=tokenizer)
    per_sentence = bleu_cls(tokenize=tokenizer, effective_order=True)
    _, index = np.unique(labels, return_inverse=True)
    blocks = int(index.max()) + 1
    scores, matrices = [], []
    for base, alternative in rows_by_seed:
        points, per_side = [], []
        for rows in (base, alternative):
            if len(rows) != len(labels):
                raise ValueError("Each BLEU row needs a cluster ID")
            counts = np.asarray([bleu_stats(per_sentence, r["hypothesis"], r["reference"])
                                 for r in rows])
            cluster = np.zeros((blocks, counts.shape[1]), np.int64)
            np.add.at(cluster, index, counts)
            per_side.append(cluster)
            points.append(corpus_bleu_from_stats(metric, counts.sum(0)))
        matrices.append(np.stack(per_side))
        scores.append(points)
    matrices = np.stack(matrices)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        picks = rng.integers(blocks, size=blocks)
        resampled = matrices[:, :, picks].sum(2)
        deltas.append(float(np.mean([corpus_bleu_from_stats(metric, y)
                                     - corpus_bleu_from_stats(metric, x) for x, y in resampled])))
    point = np.asarray(scores)
    return {"per_seed_bleu4_baseline_then_candidate": point.tolist(),
            "delta_bleu4": float(np.mean(point[:, 1] - point[:, 0])),
            "ci_95_delta_bleu4_fixed_seeds": np.quantile(deltas, [.025, .975]).tolist()}


def sign_matches(hyp, ref) -> tuple[int, list[int]]:
    """Edit distance and the reference positions read correctly, in order, on one optimal alignment."""
    hyp, ref = list(hyp), list(ref)
    d = np.zeros((len(hyp) + 1, len(ref) + 1), int)
    d[:, 0], d[0] = np.arange(len(hyp) + 1), np.arange(len(ref) + 1)
    for i in range(1, len(hyp) + 1):
        for j in range(1, len(ref) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (hyp[i - 1] != ref[j - 1]))
    i, j, hit = len(hyp), len(ref), []
    while i and j:
        if hyp[i - 1] == ref[j - 1] and d[i, j] == d[i - 1, j - 1]:
            hit.append(j - 1)
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(d[-1, -1]), hit[::-1]


def sign_recall(preds, targets) -> float:
    """Percent of reference glosses that a sign reader finds, in order, in the produced motion.

    `preds` are gloss sequences read from generated motion by one frozen reader and `targets` the
    annotated ones. Always report it next to the same reader on ground-truth motion.
    """
    return 100 * sum(len(sign_matches(h, r)[1]) for h, r in zip(preds, targets, strict=True)) / sum(map(len, targets))


# ---------------------------------------------------------------------------
# Companions of DTW-JPE: does a motion sign its own sentence? (methods/articulator_flow/docs/03, 3.8)
#
# DTW-JPE adds the cost up along the path and measures a hand from its wrist, so a short clip, a small
# movement and bent fingers all lower it without better signing. To be reported next to it:
#   length_ratio     all frames of the predictions / all frames of the references
#   wrist_range_*    spread of a wrist around its mean place, predicted / reference, median over clips. Over the
#                    whole clip it can be met by lowering the arms at the first and last frame alone;
#                    wrist_range_inside_* leaves out half a second at both ends, and so does movement_*
#   part_error_*     arms from the pelvis, direction of the palms, fingers seen from the palm: mean along
#                    ONE path of the whole person, in units of the distance between two different
#                    reference clips. 0 = the reference, 1 = another clip
#   nearness_*       100 x distance to the own reference / distance to the references of other clips,
#                    mean along the path, both motions at 100 frames (Hong and Kosecka, arXiv
#                    2606.01643, appendix G). 100 = chance; neither length nor amplitude lowers it
#   movement_*       how far the wrists (from the pelvis) and the fingers (seen from the palm) get within
#                    8 frames, a third of a second, predicted / reference, median over clips: the movement
#                    in the signs, without raising the arms at the start and lowering them at the end
#   grid_locked_*    share (%) of the movement that the frame number modulo 16 alone tells, whatever the
#                    sentence: 0 for people. A generator that writes tokens in a fixed pattern can beat time
#                    with the hands, and no distance to a reference shows it
#   real_distance_*  do the pieces of a second look like pieces of real motion, whatever the sentence? Distance
#                    (cm per joint) between Gaussians fitted to all pieces of the predictions and of the
#                    references. Averaging lowers every distance to the own reference and raises this one
# Predictions and references are lists of normalised 133-D sequences.
# ---------------------------------------------------------------------------
PARTS = ("arms", "palms", "fingers")
VIEWS = ("body", "arms", "hands")


def length_ratio(preds, targets) -> float:
    return sum(map(len, preds)) / sum(map(len, targets))


def palm_frames(hand) -> np.ndarray:
    """Right-handed frame of the palm [T,3,3], columns: wrist to index knuckle, across the palm, palm normal.
    hand [T,21,3]: wrist, then four joints for each finger from thumb to little finger."""
    h = np.asarray(hand, dtype=np.float64)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)
    along = unit(h[:, 5] - h[:, 0])
    normal = unit(np.cross(along, h[:, 17] - h[:, 0]))
    return np.stack([along, np.cross(normal, along), normal], -1)


def person_parts(joints, left, right) -> dict[str, np.ndarray]:
    """Points [T,P,D] of every part, each seen from the part that carries it."""
    from slp.evaluation.smplx_fk import UPPER_BODY_IDX

    joints = np.asarray(joints, dtype=np.float64)
    hands = [np.asarray(h, dtype=np.float64) - np.asarray(h, dtype=np.float64)[:, :1] for h in (left, right)]
    frames = [palm_frames(h) for h in hands]
    return dict(arms=joints[:, list(UPPER_BODY_IDX)] - joints[:, :1],
                palms=np.stack([f.reshape(-1, 9) for f in frames], 1),
                fingers=np.concatenate([h @ f for h, f in zip(hands, frames)], 1))


def _point_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[Ta,Tb] mean distance of corresponding points of a [Ta,P,D] and b [Tb,P,D]."""
    return np.linalg.norm(a[:, None] - b[None], axis=-1).mean(-1)


def part_units(references: list[dict], pairs: int = 512, rounds: int = 5, seed: int = 0) -> dict[str, float]:
    """Mean distance of every part between two different clips, on their best common path. The path depends
    on the units and the units on the path; a few rounds settle both."""
    if len(references) < 2:
        raise ValueError("needs at least two reference clips")
    rng, costs = np.random.default_rng(seed), []
    while len(costs) < pairs:
        a, b = rng.integers(len(references), size=2)
        if a != b:
            costs.append({k: _point_cost(references[a][k], references[b][k]) for k in PARTS})
    units = {k: float(np.mean([c[k].mean() for c in costs])) for k in PARTS}
    for _ in range(rounds):
        paths = [dtw_path(sum(c[k] / units[k] for k in PARTS)) for c in costs]
        units = {k: float(np.concatenate([c[k][p] for c, p in zip(costs, paths)]).mean()) for k in PARTS}
    return units


def part_errors(prediction: dict, reference: dict, units: dict[str, float]) -> list[float]:
    """Error of arms, palms and fingers along the one best path of the whole person, in the given units."""
    cost = {k: _point_cost(prediction[k], reference[k]) / units[k] for k in PARTS}
    path = dtw_path(sum(cost.values()))
    return [float(cost[k][path].mean()) for k in PARTS]


def person_views(joints, left, right, frames: int = 100) -> list[np.ndarray]:
    """Three vectors per frame at `frames` frames: 44 upper-body and finger joints from the pelvis,
    shoulders, elbows and wrists from the neck, 21 joints of each hand from its wrist."""
    at = np.linspace(0, len(joints) - 1, frames).round().astype(int)
    j, l, r = (np.asarray(x, dtype=np.float64)[at] for x in (joints, left, right))
    upper = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, *range(25, 55)]
    return [x.reshape(frames, -1) for x in (j[:, upper] - j[:, :1], j[:, 16:22] - j[:, 12:13], np.concatenate([l - l[:, :1], r - r[:, :1]], 1))]


def nearness(predictions: list[list[np.ndarray]], references: list[list[np.ndarray]], others: int = 8, seed: int = 0) -> np.ndarray:
    """[N, views]: 100 x distance to the own reference / mean distance to `others` other references."""
    from scipy.spatial.distance import cdist

    def far(a, b):
        cost, steps = dtw_cost(cdist(a, b))
        return cost / steps

    n, rng, out = len(references), np.random.default_rng(seed), []
    if n < 2:
        raise ValueError("needs at least two clips")
    for i, p in enumerate(predictions):
        rest = rng.choice(np.delete(np.arange(n), i), min(others, n - 1), replace=False)
        out.append([100 * far(x, references[i][v]) / np.mean([far(x, references[k][v]) for k in rest]) for v, x in enumerate(p)])
    return np.asarray(out)


_PERSON_CACHE: dict = {}


def _persons(seqs) -> list[tuple]:
    """(parts, views, wrists from the pelvis [T,2,3]) of normalised 133-D sequences; the last lists are kept."""
    hit = _PERSON_CACHE.get(id(seqs))
    if hit is not None and hit[0] is seqs:
        return hit[1]
    from slp.evaluation.smplx_fk import default_fk

    fk, out = default_fk(), []
    for x in seqs:
        j, l, r = (a.cpu().numpy() for a in fk(np.asarray(x)))
        out.append((person_parts(j, l, r), person_views(j, l, r), j[:, 20:22] - j[:, :1]))
    if len(_PERSON_CACHE) > 3:
        _PERSON_CACHE.clear()
    _PERSON_CACHE[id(seqs)] = (seqs, out)
    return out


def inside(x, ends: int = 12):
    """x without its first and last `ends` frames (half a second), where the arms are raised and lowered; a clip of less than
    4 x `ends` frames loses a quarter at each end"""
    k = min(ends, len(x) // 4)
    return x[k : len(x) - k]


def _wrist_range(side: int, inner: bool = False) -> Callable:
    def spread(person):
        w = inside(person[2][:, side]) if inner else person[2][:, side]
        return np.sqrt(((w - w.mean(0)) ** 2).sum(-1).mean())

    def fn(preds, targets) -> float:
        return float(np.median([spread(p) / max(spread(t), 1e-4) for p, t in zip(_persons(preds), _persons(targets))]))
    fn.__name__ = f"wrist_range_{'inside_' * inner}{('left', 'right')[side]}"
    return fn


def movement_within(x, lag: int = 8) -> float:
    """root mean square way of points [T,P,3] within `lag` frames; a clip that is not longer: from its first to its last frame"""
    x = np.asarray(x, dtype=np.float64)
    lag = min(lag, max(1, len(x) - 1))
    return float(np.sqrt(np.square(x[lag:] - x[:-lag]).sum(-1).mean())) if len(x) > 1 else 0.0


def grid_locked(clips, period: int = 16, ends: int = 8) -> float:
    """clips: list of [T,...]. Share (%) of the movement around the mean of every clip that the mean pose at each of `period`
    places of the frame grid explains. The first and last frames, where the arms are raised and lowered, are left out."""
    x, at = [], []
    for c in clips:
        c = np.asarray(c, dtype=np.float64).reshape(len(c), -1)[ends:-ends or None]
        if len(c) > 1:
            x.append(c - c.mean(0))
            at.append((np.arange(len(c)) + ends) % period)
    if not x:
        raise ValueError("no clip is long enough")
    x, at = np.concatenate(x), np.concatenate(at)
    means = np.array([x[at == k].mean(0) if (at == k).any() else np.zeros(x.shape[1]) for k in range(period)])
    return float(100 * np.square(means[at]).sum() / max(np.square(x).sum(), 1e-12))


def motion_pieces(points, frames: int = 25, step: int = 5, waves: int = 8) -> np.ndarray:
    """[T,P,3] -> [pieces, P*3*waves]: pieces of `frames` frames, `step` apart, as their slowest cosine waves (at 25 frames per
    second all that is slower than 3.5 Hz; the shaking of pose estimates is faster). The squared distance between two pieces is
    then the mean over frames and points."""
    from scipy.fft import dct

    x = np.asarray(points, dtype=np.float64)
    at = np.arange(0, len(x) - frames + 1, step)
    if not len(at):
        return np.zeros((0, x[0].size * waves))
    pieces = np.stack([x[t : t + frames].reshape(frames, -1) for t in at])
    return dct(pieces, axis=1, norm="ortho")[:, :waves].reshape(len(at), -1) / np.sqrt(frames * x.shape[1])


def real_distance(predictions, references) -> float:
    """Lists of [T,P,3]: 2-Wasserstein distance between Gaussians fitted to the pieces of both sides, in the unit of the points."""
    a, b = (np.concatenate([motion_pieces(x) for x in side]) for side in (predictions, references))
    if min(len(a), len(b)) < 2:
        raise ValueError("no clip is long enough")
    return float(np.sqrt(max(frechet_distance(a, b), 0.0)))


def _real_distance(part: str) -> Callable:
    """arms: elbows and wrists around their mean place in the clip, for no sentence tells where a signer sits and how high they
    hold their hands; fingers: the ten finger tips, seen from the palm"""
    from slp.evaluation.smplx_fk import UPPER_BODY_IDX

    at = [list(UPPER_BODY_IDX).index(j) for j in (18, 19, 20, 21)] if part == "arms" else [21 * h + f for h in (0, 1) for f in (4, 8, 12, 16, 20)]

    def points(person):
        x = person[0][part][:, at]
        return x - x.mean(0) if part == "arms" else x

    def fn(preds, targets) -> float:
        return 100 * real_distance([points(p) for p in _persons(preds)], [points(t) for t in _persons(targets)])
    fn.__name__ = f"real_distance_{part}"
    return fn


def _movement(part: str) -> Callable:
    def way(person, side):
        return movement_within(inside(person[2][:, side : side + 1] if part == "wrists" else person[0]["fingers"][:, 21 * side : 21 * side + 21]))

    def fn(preds, targets) -> float:
        return float(np.median([np.mean([way(p, s) / max(way(t, s), 1e-4) for s in (0, 1)]) for p, t in zip(_persons(preds), _persons(targets))]))
    fn.__name__ = f"movement_{part}"
    return fn


def _grid_locked(part: str) -> Callable:
    def fn(preds, targets=None) -> float:
        return grid_locked([p[0][part] for p in _persons(preds)])
    fn.__name__ = f"grid_locked_{part}"
    return fn


_COMPANION_CACHE: dict = {}


def _companions(kind: str, preds, targets) -> np.ndarray:
    hit = _COMPANION_CACHE.get(kind)
    if hit is not None and hit[0] is preds and hit[1] is targets:
        return hit[2]
    p, t = _persons(preds), _persons(targets)
    if kind == "part":
        units = part_units([x[0] for x in t])
        res = np.asarray([part_errors(a[0], b[0], units) for a, b in zip(p, t)])
    else:
        res = nearness([x[1] for x in p], [x[1] for x in t])
    _COMPANION_CACHE[kind] = (preds, targets, res)
    return res


def _companion(kind: str, column: int | None, name: str) -> Callable:
    def fn(preds, targets) -> float:
        res = _companions(kind, preds, targets)
        return float(res.mean() if column is None else res[:, column].mean())
    fn.__name__ = name
    return fn


wrist_range_left, wrist_range_right = _wrist_range(0), _wrist_range(1)
wrist_range_inside_left, wrist_range_inside_right = _wrist_range(0, True), _wrist_range(1, True)
part_error_arms, part_error_palms, part_error_fingers = (_companion("part", i, f"part_error_{k}") for i, k in enumerate(PARTS))
part_error_all = _companion("part", None, "part_error_all")
nearness_body, nearness_arms, nearness_hands = (_companion("near", i, f"nearness_{k}") for i, k in enumerate(VIEWS))
movement_wrists, movement_fingers = _movement("wrists"), _movement("fingers")
grid_locked_arms, grid_locked_palms, grid_locked_fingers = (_grid_locked(k) for k in PARTS)
real_distance_arms, real_distance_fingers = _real_distance("arms"), _real_distance("fingers")


METRICS: dict[str, Callable] = {
    "sign_recall": sign_recall,
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "dtw_jpe": dtw_jpe,
    "dtw_jpe_norm": dtw_jpe_norm,
    "sibleu_unigram": sibleu_unigram,
    "sibleu4": sibleu4,
    "soke_dtw_jpe_all": soke_dtw_jpe_all,
    "soke_dtw_jpe_body": soke_dtw_jpe_body,
    "soke_dtw_jpe_hand": soke_dtw_jpe_hand,
    "soke_dtw_pa_jpe_all": soke_dtw_pa_jpe_all,
    "soke_dtw_pa_jpe_body": soke_dtw_pa_jpe_body,
    "soke_dtw_pa_jpe_hand": soke_dtw_pa_jpe_hand,
    "soke_dtw_pa_jpe_body_ua": soke_dtw_pa_jpe_body_ua,
    "soke_speed_ratio_body": soke_speed_ratio_body,
    "soke_speed_ratio_hand": soke_speed_ratio_hand,
    "soke_accel_ratio_body": soke_accel_ratio_body,
    "soke_accel_ratio_hand": soke_accel_ratio_hand,
    "length_ratio": length_ratio,
    "wrist_range_left": wrist_range_left,
    "wrist_range_right": wrist_range_right,
    "wrist_range_inside_left": wrist_range_inside_left,
    "wrist_range_inside_right": wrist_range_inside_right,
    "part_error_arms": part_error_arms,
    "part_error_palms": part_error_palms,
    "part_error_fingers": part_error_fingers,
    "part_error_all": part_error_all,
    "nearness_body": nearness_body,
    "nearness_arms": nearness_arms,
    "nearness_hands": nearness_hands,
    "movement_wrists": movement_wrists,
    "movement_fingers": movement_fingers,
    "grid_locked_arms": grid_locked_arms,
    "grid_locked_palms": grid_locked_palms,
    "grid_locked_fingers": grid_locked_fingers,
    "real_distance_arms": real_distance_arms,
    "real_distance_fingers": real_distance_fingers,
}
