"""Gradient / TAG affinity audit repeated on the SSL_SLP R1 frame model (protocol 07 §10.3).

"Repeat gradient/proxy audit on frame model (different shape, shared params, mask target
definition), do not transplant core affinities."  The algebra is the core one (``affinity``):

* per-family gradients of the R1 frame-JEPA loss with respect to the shared online frame
  encoder (the predictor and mask token are family-specific heads in TAG's sense);
* gradient Gram ``K``, cosine, magnitude similarity;
* first-order ``A_lin[i, j] = eta g_i . g_j / L_j`` and the exact TAG lookahead
  ``Z[i, j] = 1 - L_j(theta - eta g_i) / L_j(theta)`` on the same batch, masks and teacher
  targets (the EMA teacher is not part of theta);
* weighted incoming affinity of every requested group, time-averaged over checkpoints.

Each family's mask is drawn with the same key per batch, so families differ only in geometry.
"""

import numpy as np
import torch

from . import affinity as aff
from . import families as fam
from .frame_policy import AffinityFramePolicy
from .ssl_slp.data import PoseDataset, collate_microbatches


def measurement_batches(split, indices, *, batches, batch_size, crop, seed):
    """Deterministic train batches (clip choice and crop from ``seed``), CPU tensors."""
    rng = np.random.default_rng([seed, 1013])
    out = []
    for b in range(batches):
        chosen = rng.choice(len(indices), size=min(batch_size, len(indices)), replace=False)
        data = PoseDataset(split, crop=crop, indices=[indices[i] for i in chosen], seed=seed)
        torch.manual_seed(seed * 100003 + b)  # PoseDataset crops use the global torch stream
        items = [data[i] for i in range(len(data))]
        out.append(collate_microbatches(items, len(items))[0])
    return out


def _losses(model, batch, masks):
    return {f: model.loss(batch.values, batch.lengths, m)["loss"] for f, m in masks.items()}


@torch.no_grad()
def _lookahead(model, params, grads, batch, masks, eta):
    """``L_j(theta - eta g_i)`` for every source ``i`` (rows) and target ``j`` (columns)."""
    names = list(masks)
    saved = [p.detach().clone() for p in params]
    out = np.full((len(names), len(names)), np.nan)
    try:
        for i, src in enumerate(names):
            offset = 0
            for p in params:
                n = p.numel()
                p.sub_(eta * grads[src][offset:offset + n].view_as(p).to(p.dtype))
                offset += n
            after = _losses(model, batch, masks)
            out[i] = [float(after[f]) for f in names]
            for p, s in zip(params, saved, strict=True):
                p.copy_(s)
    finally:
        for p, s in zip(params, saved, strict=True):
            p.copy_(s)
    return out


def observe(model, batch, families, *, bank, seed, draw, eta, direction_only=False):
    """One batch: Gram, first-order and exact lookahead matrices over ``families``.

    ``direction_only`` mirrors the core option: every lookahead step has the fixed norm
    ``delta = median_i(eta |g_i|)`` along ``g_i`` (``A_lin`` keeps the plain ``eta``).
    """
    training = model.training
    model.eval()  # deterministic forward; dropout-free measurement (core convention)
    try:
        params = [p for p in model.online.parameters() if p.requires_grad]
        masks = {}
        for f in families:
            policy = AffinityFramePolicy(f, {f: 100.0}, bank=bank)
            masks[f], _ = policy.sample_batch(batch.lengths, seed=seed, draw_index=draw,
                                              meta=batch.meta, max_len=batch.values.shape[1])
        grads, losses = {}, {}
        for f in families:
            loss = model.loss(batch.values, batch.lengths, masks[f])["loss"]
            g = torch.autograd.grad(loss, params, allow_unused=True)
            grads[f] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1).double()
                                  for x, p in zip(g, params, strict=True)])
            losses[f] = float(loss.detach())
        G = torch.stack([grads[f] for f in families])
        K = (G @ G.T).cpu().numpy()
        L = np.asarray([losses[f] for f in families])
        steps = {f: grads[f].float() for f in families}
        if direction_only:
            n = G.norm(dim=1)
            delta = float(torch.median(eta * n))
            steps = {f: steps[f] * (delta / (eta * float(n[i])))
                     if eta > 0 and float(n[i]) > 0 else steps[f]
                     for i, f in enumerate(families)}
        after = _lookahead(model, params, steps, batch, masks, eta)
    finally:
        model.train(training)
    Z = aff.relative_change(L[None, :], after)
    C, n, _ = aff.cosine(K)
    return {"K": K, "loss": L, "A_lin": aff.first_order(K, L, eta), "Z": Z,
            "cosine": C, "norm": n, "magnitude": aff.magnitude_similarity(n)}


def audit(models, batches, families, groups, *, bank, seed, eta, direction_only=False):
    """Time-averaged frame-model affinities; ``models`` maps checkpoint step -> SignJEPA."""
    families = list(families)
    by_step = {"Z": {}, "A_lin": {}, "cosine": {}}
    raw = {}
    for step, model in models.items():
        rows = [observe(model, b, families, bank=bank, seed=seed, draw=i, eta=eta,
                        direction_only=direction_only)
                for i, b in enumerate(batches)]
        raw[step] = rows
        for key in by_step:
            by_step[key][step] = [r[key] for r in rows]
    averaged = {k: aff.time_average(v)[0] for k, v in by_step.items()}
    index = {f: i for i, f in enumerate(families)}
    ranked = {}
    for name, weights in groups.items():
        p = np.zeros(len(families))
        for f, w in fam.validate_weights(weights).items():
            if f not in index:
                raise ValueError(f"Group {name} uses unmeasured family {f}")
            p[index[f]] = w / 100
        ranked[name] = {key: aff.summarize_incoming(aff.incoming(averaged[key], p), p)
                        for key in ("Z", "A_lin")}
    off = ~np.eye(len(families), dtype=bool)
    pairs = [r["cosine"][off] for rows in raw.values() for r in rows]
    return {"families": families, "eta": eta, "direction_only": bool(direction_only),
            "checkpoints": sorted(models),
            "batches": len(batches), "seed": seed,
            "Z": averaged["Z"].tolist(), "A_lin": averaged["A_lin"].tolist(),
            "cosine": averaged["cosine"].tolist(),
            "conflict_rate": aff.conflict_rate(np.concatenate(pairs)) if pairs else np.nan,
            "groups": ranked,
            "note": "R1 frame-model affinities (07 §10.3); not comparable in scale with core"
                    " patch-2 values and never substituted for them"}
