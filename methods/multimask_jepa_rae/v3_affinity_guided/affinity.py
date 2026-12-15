"""Gradient-Gram and TAG-style affinity algebra (protocol 07 §4.2-§4.3), model free.

Conventions (verified against the sources, 2026-12-09):

* PCGrad (Yu et al. 2020, Def. 1-2): gradients *conflict* when ``cos(g_i, g_j) < 0``; magnitude
  similarity ``Phi = 2 |g_i| |g_j| / (|g_i|^2 + |g_j|^2)``.
* TAG (Fifty et al. 2021, Eq. 1): ``Z_{i->j} = 1 - L_j(theta - eta g_i) / L_j(theta)`` with the
  heads and batch fixed and an SGD lookahead on the shared parameters only; a positive value
  is a local loss reduction.  §4.2: affinity of a group onto ``j`` = average of the pairwise
  affinities of the other members onto ``j``; TAG time-averages pairs first.
* ETAP (Ayman et al. 2026, Eq. 5-7): first-order score without momentum
  ``z_{i->j} = eta g_j . g_i / L_j``; group onto ``t`` = ``1/(|G|-1) sum_{j != t} z_{j->t}``.

Protocol 07 generalizes the group average to the actual sampling weights ``p`` renormalized
without the target, ``a_j(S) = sum_{i in S, i != j} p_i A_{i->j} / (1 - p_j)``, which equals the
TAG/ETAP average for equal weights.  Undefined quantities are NaN, never zero.
"""

import itertools
import math

import numpy as np

LOSS_FLOOR = 1e-8
REL_NORM_FLOOR = 1e-6
ABS_NORM_FLOOR = 1e-20


def array(x):
    """JSON rows store NaN as None; restore a float64 array."""
    return np.array([[np.nan if v is None else v for v in row] for row in x], dtype=float) \
        if len(x) and isinstance(x[0], (list, tuple)) else \
        np.array([np.nan if v is None else v for v in x], dtype=float)


def jsonable(x):
    """Replace NaN/inf by None recursively for ``json.dumps(..., allow_nan=False)``."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def norms(K):
    d = np.diag(np.asarray(K, dtype=float)).copy()
    d[d < 0] = np.nan
    return np.sqrt(d)


def defined_norms(n, rel_floor=REL_NORM_FLOOR, abs_floor=ABS_NORM_FLOOR):
    """A norm is usable when finite, above an absolute floor and a floor relative to the max."""
    finite = np.isfinite(n)
    top = np.nanmax(n) if finite.any() else np.nan
    return finite & (n > abs_floor) & (n > rel_floor * (top if np.isfinite(top) else 0))


def cosine(K, *, rel_floor=REL_NORM_FLOOR, abs_floor=ABS_NORM_FLOOR):
    """``C_ij = K_ij / (n_i n_j)``; undefined (NaN) for a near-zero or missing gradient."""
    K = np.asarray(K, dtype=float)
    n = norms(K)
    ok = defined_norms(n, rel_floor, abs_floor)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = K / np.outer(n, n)
    C[~(ok[:, None] & ok[None, :])] = np.nan
    return np.clip(C, -1, 1), n, ok


def cross_cosine(Kcross, n_rows, n_cols, ok_rows, ok_cols):
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.asarray(Kcross, dtype=float) / np.outer(n_rows, n_cols)
    C[~(ok_rows[:, None] & ok_cols[None, :])] = np.nan
    return np.clip(C, -1, 1)


def magnitude_similarity(n):
    """PCGrad Def. 2 for every pair; NaN when either norm is missing."""
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * np.outer(n, n) / (n[:, None] ** 2 + n[None, :] ** 2)


def weight_vector(weights, families):
    """Group sampling weights as a probability vector over ``families`` (zero outside S)."""
    p = np.array([float(weights.get(f, 0.)) for f in families])
    if (p < 0).any() or p.sum() <= 0:
        raise ValueError("Group weights must be nonnegative with positive mass")
    return p / p.sum()


def group_gradient(K, p, *, rel_floor=REL_NORM_FLOOR, abs_floor=ABS_NORM_FLOOR):
    """Inner-product statistics of ``g_S = sum_i p_i g_i`` from the Gram matrix alone.

    Returns ``norm`` = sqrt(p'Kp), ``dot[i]`` = (Kp)_i = g_i . g_S, ``cos[i]`` = cos(g_i, g_S),
    ``cos_loo[i]`` = cos(g_i, g_{-i}) with p renormalized excluding i (cross-mask only) and the
    cancellation ratio ``r_cancel = |g_S| / sum_i p_i |g_i|``.  Entries outside the support of p
    are NaN.  Any NaN inside the support makes the whole group undefined for that observation.
    """
    K = np.asarray(K, dtype=float)
    p = np.asarray(p, dtype=float)
    support = p > 0
    out = {"norm": np.nan, "dot": np.full(len(p), np.nan), "cos": np.full(len(p), np.nan),
           "cos_loo": np.full(len(p), np.nan), "r_cancel": np.nan}
    sub = K[np.ix_(support, support)]
    if not np.isfinite(sub).all():
        return out
    n = norms(K)
    ok = defined_norms(n, rel_floor, abs_floor)
    if not ok[support].all():
        return out
    q = p[support]
    kp = sub @ q
    squared = float(q @ kp)
    norm = math.sqrt(max(squared, 0.))
    out["norm"] = norm
    idx = np.flatnonzero(support)
    out["dot"][idx] = kp
    if norm > abs_floor:
        out["cos"][idx] = np.clip(kp / (n[idx] * norm), -1, 1)
    denominator = float(q @ n[idx])
    out["r_cancel"] = norm / denominator if denominator > 0 else np.nan
    if len(idx) >= 2:
        for a, i in enumerate(idx):
            r = q.copy()
            r[a] = 0
            r /= r.sum()
            other = math.sqrt(max(float(r @ sub @ r), 0.))
            if other > abs_floor:
                out["cos_loo"][i] = float(np.clip((sub[a] @ r) / (n[i] * other), -1, 1))
    return out


def relative_change(before, after, floor=LOSS_FLOOR):
    """TAG Eq. 1, ``1 - L_after / L_before``; NaN when the base loss is at the floor."""
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = (before - after) / before
    return np.where(np.isfinite(before) & (before > floor), value, np.nan)


def first_order(Kcross, target_losses, eta, floor=LOSS_FLOOR):
    """ETAP Eq. 5 without momentum: ``A_lin[i, j] = eta K[i, j] / L_j`` (rows: update source)."""
    L = np.asarray(target_losses, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        A = eta * np.asarray(Kcross, dtype=float) / L[None, :]
    A[:, ~(np.isfinite(L) & (L > floor))] = np.nan
    return A


def incoming(A, p):
    """Weighted incoming affinity onto each member: ``sum_{i != j} p_i A[i,j] / (1 - p_j)``.

    ``A`` rows are update sources and columns targets.  Members are the support of ``p``.
    A target whose incoming cells contain NaN is NaN (no silent zero filling).
    """
    A = np.asarray(A, dtype=float)
    p = np.asarray(p, dtype=float)
    support = np.flatnonzero(p > 0)
    out = np.full(len(p), np.nan)
    if len(support) < 2:
        return out
    for j in support:
        others = [i for i in support if i != j]
        cells = A[others, j]
        if np.isfinite(cells).all():
            out[j] = float(p[others] @ cells / (1 - p[j]))
    return out


def summarize_incoming(a, p):
    values = np.asarray(a, dtype=float)[np.asarray(p) > 0]
    if not len(values) or not np.isfinite(values).all():
        return {"mean_incoming": np.nan, "worst_incoming": np.nan}
    return {"mean_incoming": float(values.mean()), "worst_incoming": float(values.min())}


def time_average(by_step):
    """Equal weight per predeclared checkpoint; NaN-aware observation mean within a checkpoint.

    ``by_step`` maps step -> list of same-shaped arrays (one per observation).  Returns the
    average, the number of contributing observations and of contributing checkpoints per cell.
    """
    steps = sorted(by_step)
    if not steps:
        raise ValueError("No checkpoints to average")
    means, counts = [], []
    for step in steps:
        stack = np.stack([np.asarray(x, dtype=float) for x in by_step[step]])
        valid = np.isfinite(stack)
        count = valid.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            means.append(np.where(count > 0, np.where(valid, stack, 0).sum(0) / count, np.nan))
        counts.append(count)
    means = np.stack(means)
    present = np.isfinite(means)
    n_steps = present.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(n_steps > 0, np.where(present, means, 0).sum(0) / n_steps, np.nan)
    return avg, np.stack(counts).sum(0), n_steps


def distribution(values):
    """Descriptive statistics over valid observations (no decision threshold)."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {"n": 0, "mean": np.nan, "std": np.nan, "median": np.nan, "p10": np.nan}
    return {"n": int(len(v)), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
            "median": float(np.median(v)), "p10": float(np.quantile(v, .10))}


def conflict_rate(values, threshold=0.):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.mean(v < threshold)) if len(v) else np.nan


def subsets(families, sizes=(2, 3, 4)):
    for size in sizes:
        yield from itertools.combinations(range(len(families)), size)
